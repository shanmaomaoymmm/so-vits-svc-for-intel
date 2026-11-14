import logging
import math
import multiprocessing
import os
import re
import signal
import sys
import time

# XPU 环境变量必须在 import torch 之前设置！
# Intel Arc A770 优化
os.environ['NEOReadDebugKeys'] = '1'
os.environ['ClDeviceGlobalMemSizeAvailablePercent'] = '100'
os.environ['SYCL_CACHE_PERSISTENT'] = '1'
os.environ['ONEDEV_ENABLE_PROFILING'] = '0'
os.environ['ZE_AFFINITY_MASK'] = '0'
os.environ['LevelZeroEnableLargeBar'] = '1'
# 关键：限制线程数避免系统崩溃（2线程足够，不会耗尽内存）
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.amp import GradScaler, autocast
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import modules.commons as commons
import utils
from data_utils import TextAudioCollate, TextAudioSpeakerLoader
from models import (
    CombinedDiscriminator,
    SynthesizerTrn,
)
from modules.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from modules.mel_processing import mel_spectrogram_torch, spec_to_mel_torch
from modules.stft_loss import MultiResolutionSTFTLoss, DEFAULT_RESOLUTIONS

logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('numba').setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# 配置读取
# ---------------------------------------------------------------------------
# utils.InferHParams.__getattr__ 对未知键返回 None，因此 getattr(obj, key, default)
# 不会回退到 default，而是返回 None。这里统一把 None 视作"未配置"。
def cfg(node, key, default):
    val = getattr(node, key, None)
    return default if val is None else val


# ---------------------------------------------------------------------------
# 优雅停机：中断时存一份"仅用于续训"的状态，且不写进 logs/
# ---------------------------------------------------------------------------
# 常规 checkpoint 只在 global_step % eval_interval == 0 时保存，所以强行中断
# 最多会丢掉 eval_interval 步（当前配置下 2000 步 ≈ 3.4 小时）的计算量。
# 这里提供两条触发路径，都在**跑完当前优化步之后**才真正停下：
#   1. SIGINT/SIGTERM/SIGBREAK（前台 Ctrl+C、POSIX kill）
#   2. <resume_dir>/STOP 文件出现（后台运行也行，Windows 上尤其可靠，
#      因为 Windows 的 Stop-Process 发不出可捕获的 SIGTERM）
# 保存目标是 <resume_dir>/（默认 resume_state/，在 logs/ 之外），
# 只用于续训，不参与最终结果；一旦 logs/ 里出现了步数更高的正式 checkpoint，
# 这份临时状态会被自动清理。
_STOP = {"requested": False, "reason": "", "signals": 0}


def resume_dir_of(hps):
    d = str(cfg(hps.train, 'resume_dir', 'resume_state'))
    return d if os.path.isabs(d) else os.path.abspath(d)


def stop_file_of(hps):
    return os.path.join(resume_dir_of(hps), 'STOP')


def _install_stop_handlers():
    """Turn Ctrl+C / SIGTERM into a request to checkpoint-and-exit.

    The first signal asks for a graceful stop (save, then exit).  A second
    signal aborts immediately without saving, which is what you want if the
    checkpoint write itself is what you are trying to escape.
    """
    def _handler(signum, _frame):
        _STOP["signals"] += 1
        if _STOP["signals"] >= 2:
            print("\n[STOP] second interrupt: aborting now WITHOUT saving", flush=True)
            raise SystemExit(1)
        _STOP["requested"] = True
        _STOP["reason"] = f"signal {signum}"
        print(f"\n[STOP] caught signal {signum}: will save a resume checkpoint "
              f"after the current step and exit (signal again to abort now).",
              flush=True)

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            # not the main thread / unsupported on this platform
            pass


def stop_requested(hps):
    """Return a human-readable reason if a graceful stop was asked for."""
    if _STOP["requested"]:
        return _STOP["reason"] or "signal"
    stop_file = stop_file_of(hps)
    if os.path.exists(stop_file):
        _STOP["requested"] = True
        _STOP["reason"] = f"stop file {stop_file}"
        return _STOP["reason"]
    return None


def _ckpt_step_of(path):
    """Step number from a `G_1234.pth` style filename, or -1."""
    m = re.search(r'_(\d+)\.pth$', os.path.basename(path))
    return int(m.group(1)) if m else -1


def save_resume_state(net_g, net_d, optim_g, optim_d, hps, step, epoch):
    """Write a resume-only checkpoint pair outside logs/, keeping just this pair."""
    rdir = resume_dir_of(hps)
    os.makedirs(rdir, exist_ok=True)
    stale = [os.path.join(rdir, f) for f in os.listdir(rdir)
             if f.endswith('.pth') and (f.startswith('G_') or f.startswith('D_'))]
    gpath = os.path.join(rdir, f"G_{step}.pth")
    dpath = os.path.join(rdir, f"D_{step}.pth")
    # write the new pair first (atomically), then drop anything older
    utils.save_checkpoint(net_g, optim_g, hps.train.learning_rate, epoch, gpath,
                          extra={'global_step': step, 'resume_only': True})
    utils.save_checkpoint(net_d, optim_d, hps.train.learning_rate, epoch, dpath,
                          extra={'global_step': step, 'resume_only': True})
    for p in stale:
        if p not in (gpath, dpath):
            try:
                os.remove(p)
            except OSError:
                pass
    return gpath, dpath


def prune_resume_state(hps, step):
    """Drop the temporary state once a regular checkpoint has caught up."""
    rdir = resume_dir_of(hps)
    if not os.path.isdir(rdir):
        return
    for f in os.listdir(rdir):
        if not f.endswith('.pth'):
            continue
        p = os.path.join(rdir, f)
        if _ckpt_step_of(p) <= step:
            try:
                os.remove(p)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# 学习率调度：把 LR 表示为 global_step 的纯函数
# ---------------------------------------------------------------------------
# 原实现用 ExponentialLR(lr_decay=0.985)，每 lr_decay_steps(=1000) 步乘一次。
# 这在 max_steps=200k 时到 170k 步已经把 LR 从 1e-4 压到 7.8e-6（13 倍衰减），
# 一旦把 max_steps 提到 1M，LR 会在约 500k 步时衰减到 ~5e-8 而实际冻结训练。
# 余弦退火以训练总步数为周期，衰减量与训练长度自洽，且续训时可从 global_step
# 精确重算，不再需要任何 "修正 LR" 的补丁。
def compute_lr(hps, step):
    """Return the generator learning rate for ``step`` (0-based)."""
    lr_max = float(hps.train.learning_rate)
    schedule = str(cfg(hps.train, 'lr_schedule', 'cosine')).lower()
    warmup = int(cfg(hps.train, 'warmup_steps', 0) or 0)
    horizon = int(cfg(hps.train, 'lr_horizon_steps', 0) or 0)
    if horizon <= 0:
        horizon = int(cfg(hps.train, 'max_steps', 0) or 0)

    if warmup > 0 and step < warmup:
        # 线性 warmup，避免第一步就用满学习率
        return lr_max * (step + 1) / warmup

    if schedule == 'cosine' and horizon > 0:
        min_ratio = float(cfg(hps.train, 'lr_min_ratio', 0.05))
        span = max(1, horizon - warmup)
        p = min(1.0, max(0.0, (step - warmup) / span))
        return lr_max * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p)))

    # 兜底：保留原来的指数衰减行为
    gamma = float(cfg(hps.train, 'lr_decay', 1.0))
    decay_steps = int(cfg(hps.train, 'lr_decay_steps', 1000) or 1000)
    return lr_max * (gamma ** (step // decay_steps))


def apply_lr(optim_g, optim_d, hps, step):
    """Set generator / discriminator LRs for ``step``; returns (lr_g, lr_d)."""
    lr_g = compute_lr(hps, step)
    # TTUR: 判别器单独的学习率倍率。
    # 上一轮 loss/d 从 2.23 单调升到 2.43、loss/g/fm 从 0.83 升到 5.8，说明判别器
    # 在博弈中持续变强；让 D 走得更慢是稳定对抗训练的标准做法。
    lr_d = lr_g * float(cfg(hps.train, 'lr_ratio_d', 1.0))
    for group in optim_g.param_groups:
        group['lr'] = lr_g
    for group in optim_d.param_groups:
        group['lr'] = lr_d
    return lr_g, lr_d


# ---------------------------------------------------------------------------
# 检查点保留策略与磁盘监控
# ---------------------------------------------------------------------------
# 本仓库的 checkpoint 同时含权重与优化器状态（单对 G+D 约 1.5 GB），
# keep_ckpts = 0 表示**永不删除**，用于全量保留训练进度。
# 训练周期以天计，磁盘写满会让训练在最后阶段崩溃，所以每次保存都记录剩余空间，
# 并在首次保存后用实测体积外推总占用。
_CKPT_REPORT = {"pair_bytes": 0, "warned": False}


def describe_ckpt_policy(hps):
    eval_interval = int(cfg(hps.train, 'eval_interval', 2000) or 2000)
    max_steps = int(cfg(hps.train, 'max_steps', 0) or 0)
    keep = int(cfg(hps.train, 'keep_ckpts', 0) or 0)
    if keep > 0:
        return (f"keep_ckpts={keep} (只保留最近 {keep} 组，较早的会被删除); "
                f"eval_interval={eval_interval}")
    n = (max_steps // eval_interval) if (max_steps and eval_interval) else 0
    return (f"keep_ckpts=0 -> **全量保留**，不删除任何检查点; "
            f"eval_interval={eval_interval}, max_steps={max_steps} "
            f"-> 约 {n} 组 G/D")


def report_ckpt_disk(hps, global_step, rank, min_free_gb=20.0):
    """Log free disk space after a checkpoint save; warn when it gets low."""
    if rank != 0:
        return
    try:
        import shutil
        usage = shutil.disk_usage(hps.model_dir)
        free_gb = usage.free / (1024 ** 3)
        pair = 0
        for prefix in ("G", "D"):
            p = os.path.join(hps.model_dir, f"{prefix}_{global_step}.pth")
            if os.path.exists(p):
                pair += os.path.getsize(p)
        if pair and not _CKPT_REPORT["pair_bytes"]:
            _CKPT_REPORT["pair_bytes"] = pair
            eval_interval = int(cfg(hps.train, 'eval_interval', 2000) or 2000)
            max_steps = int(cfg(hps.train, 'max_steps', 0) or 0)
            keep = int(cfg(hps.train, 'keep_ckpts', 0) or 0)
            n = (max_steps // eval_interval) if (max_steps and eval_interval) else 0
            n_kept = min(n, keep) if keep > 0 else n
            print(f"[CKPT] 单组 G+D = {pair / 1024 ** 2:.0f} MB; "
                  f"按 eval_interval={eval_interval} 预计保存 {n_kept} 组 "
                  f"-> 峰值约 {pair * n_kept / 1024 ** 3:.0f} GB")
        if free_gb < min_free_gb and not _CKPT_REPORT["warned"]:
            _CKPT_REPORT["warned"] = True
            msg = (f"[CKPT][WARN] {hps.model_dir} 剩余空间仅 {free_gb:.1f} GB "
                   f"(< {min_free_gb:.0f} GB)。keep_ckpts=0 会持续增长，"
                   f"请清理旧检查点、调大 eval_interval 或减小 keep_ckpts。")
            print(msg)
            print(msg, file=sys.stderr)
    except Exception as exc:  # 监控失败绝不能影响训练
        print(f"[CKPT] disk report skipped: {exc}")



# ---------------------------------------------------------------------------
# 梯度裁剪监控（节流输出，避免每一步都刷屏）
# ---------------------------------------------------------------------------
_GRAD_REPORT = {"last_step": 0, "clip_count": 0, "peak": 0.0, "interval": 1000, "ratio": 10.0}


def _report_grad_clip(global_step, grad_norm_before, clip_value):
    """统计并节流上报梯度裁剪情况：每 interval 步汇总一次，而不是每步打印。"""
    st = _GRAD_REPORT
    if grad_norm_before > clip_value * st.get("ratio", 10.0):
        st["clip_count"] += 1
        st["peak"] = max(st["peak"], grad_norm_before)
    span = global_step - st["last_step"]
    if span >= st["interval"]:
        if st["clip_count"] > 0:
            print(f"[GRAD] step {global_step}: clipping active {st['clip_count']}/{span} steps, "
                  f"peak_before_clip={st['peak']:.1f} (clip={clip_value:g})")
        else:
            print(f"[GRAD] step {global_step}: no clipping in last {span} steps (clip={clip_value:g})")
        st["last_step"] = global_step
        st["clip_count"] = 0
        st["peak"] = 0.0

torch.backends.cudnn.benchmark = True
global_step = 0
start_time = time.time()

# os.environ['TORCH_DISTRIBUTED_DEBUG'] = 'INFO'


def attempt_load_checkpoint(checkpoint_path, model, optimizer=None, skip_optimizer=False):
    """
    尝试加载单个检查点，如果加载失败返回False
    """
    try:
        print(f"Trying to load checkpoint: {checkpoint_path}")
        model, optimizer, learning_rate, epoch_str = utils.load_checkpoint(
            checkpoint_path, model, optimizer, skip_optimizer
        )
        print(f"Successfully loaded checkpoint: {checkpoint_path}")
        return model, optimizer, learning_rate, epoch_str, True
    except Exception as e:
        print(f"Failed to load checkpoint: {checkpoint_path}, error: {str(e)}")
        return model, optimizer, 0, 0, False


def remap_discriminator_checkpoint(checkpoint_path):
    """
    将旧 MultiPeriodDiscriminator 检查点映射为 CombinedDiscriminator 格式。
    旧检查点键名: discriminators.0.convs...
    CombinedDiscriminator 期望: mpd.discriminators.0.convs...
    """
    import tempfile
    checkpoint_dict = torch.load(checkpoint_path, map_location='cpu')
    saved_state_dict = checkpoint_dict['model']
    
    # 检查是否已有 mpd. 前缀（新格式），没有则需要添加
    if not any(k.startswith('mpd.') for k in saved_state_dict.keys()):
        print("  [REMAP] Adding 'mpd.' prefix to old discriminator checkpoint keys...")
        new_state_dict = {}
        for k, v in saved_state_dict.items():
            new_state_dict[f'mpd.{k}'] = v
        checkpoint_dict['model'] = new_state_dict
        
        # 写入临时文件供 load_checkpoint 使用
        tmp = tempfile.NamedTemporaryFile(suffix='.pth', delete=False)
        torch.save(checkpoint_dict, tmp.name)
        tmp.close()
        print(f"  [REMAP] Remapped checkpoint saved to temp file")
        return tmp.name
    
    return checkpoint_path


def safe_load_latest_checkpoint(model_dir, model_name_pattern, model, optimizer=None,
                                skip_optimizer=False, extra_dirs=None):
    """
    安全地加载最新的可用检查点，如果最新检查点损坏则尝试次新的检查点。

    ``extra_dirs`` lets the caller include the resume-only directory: the
    highest step across all scanned directories wins, so a gracefully saved
    resume state is picked up over an older regular checkpoint.
    """
    dirs = [model_dir] + [d for d in (extra_dirs or []) if d and os.path.isdir(d)]
    checkpoint_paths = []
    for d in dirs:
        checkpoint_paths.extend(utils.scan_checkpoint_paths(d, model_name_pattern))

    if not checkpoint_paths:
        print(
            f"No checkpoints found for pattern {model_name_pattern} in "
            f"{dirs} -> starting from scratch")
        # 必须与调用方的 5 元组解包一致，否则全新训练时会在启动阶段抛
        # "not enough values to unpack" 并落入 except 分支，误导为加载失败。
        return model, optimizer, 0, 0, 0

    # 按步数从大到小排序。原先用 "".join(filter(str.isdigit, path))，
    # 会把目录名里的数字也算进去（logs/44k/... -> "44"+step），一旦同时扫描
    # 多个目录（如 resume_state/ 不含数字）排序就会错乱。
    checkpoint_paths.sort(key=_ckpt_step_of, reverse=True)

    # 判别器检查点需要键名映射（旧 MPD → 新 CombinedDiscriminator）
    is_discriminator = 'D_' in model_name_pattern
    
    for idx, checkpoint_path in enumerate(checkpoint_paths):
        load_path = checkpoint_path
        if is_discriminator:
            try:
                load_path = remap_discriminator_checkpoint(checkpoint_path)
            except Exception as e:
                print(f"  [REMAP] Failed to remap checkpoint: {e}")
        
        model, optimizer, learning_rate, epoch_str, success = attempt_load_checkpoint(
            load_path, model, optimizer, skip_optimizer
        )

        if success:
            global_step_val = _ckpt_step_of(checkpoint_path) + 1
            if global_step_val <= 0:
                global_step_val = 1
            return model, optimizer, learning_rate, epoch_str, global_step_val

        # 如果这是最后一个检查点仍然失败，返回初始值
        if idx == len(checkpoint_paths) - 1:
            print("All checkpoints are corrupted, starting from scratch...")
            return model, optimizer, 0, 0, 0

    return model, optimizer, 0, 0, 0


def main():
    """Assume Single Node Multi GPUs Training Only"""
    # 检测设备类型 - 仅支持XPU设备
    # 环境变量已在文件顶部 import torch 之前设置
    if torch.xpu.is_available():
        n_gpus = torch.xpu.device_count()
        device_type = 'xpu'
        print(f"XPU devices available: {n_gpus}, using XPU backend")
        print(f"XPU optimization enabled for Intel Arc A770 16GB with {multiprocessing.cpu_count()} CPU cores")
    else:
        raise RuntimeError(
            "No XPU device available. Training requires an Intel GPU.")

    assert n_gpus > 0, f"No GPU devices found. n_gpus: {n_gpus}"

    hps = utils.get_hparams()

    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = hps.train.port

    mp.spawn(run, nprocs=n_gpus, args=(n_gpus, hps, device_type))


def run(rank, n_gpus, hps, device_type):
    global global_step
    _install_stop_handlers()
    if rank == 0:
        logger = utils.get_logger(hps.model_dir)
        logger.info(hps)
        utils.check_git_hash(hps.model_dir)
        writer = SummaryWriter(log_dir=hps.model_dir)
        writer_eval = SummaryWriter(
            log_dir=os.path.join(hps.model_dir, "eval"))
        # 中断用的临时状态目录；刻意放在 logs/ 之外，不参与最终结果
        print(f"[STOP] graceful stop: Ctrl+C, or create the file "
              f"{stop_file_of(hps)}")
        logger.info(f"[STOP] resume-only state dir = {resume_dir_of(hps)} "
                    f"(outside logs/); trigger with Ctrl+C or by creating "
                    f"{stop_file_of(hps)}")

    # 对于单GPU情况，不需要初始化分布式训练
    if n_gpus > 1:  # 只在多GPU时初始化分布式训练
        if device_type == 'xpu':
            backend = 'gloo' if os.name == 'nt' else 'ccl'
            init_method = 'tcp://127.0.0.1:12355'
            dist.init_process_group(
                backend=backend, init_method=init_method, world_size=n_gpus, rank=rank)
        else:
            raise RuntimeError(f"Unsupported device type: {device_type}")
    else:
        # 单GPU模式，设置主设备
        if device_type == 'xpu':
            torch.xpu.set_device(rank)

    torch.manual_seed(hps.train.seed)

    if rank == 0:
        print(f"[DEBUG] Setting up DataLoader...")
    collate_fn = TextAudioCollate()
    # If you have enough memory, turn on this option to avoid disk IO and speed up training.
    all_in_mem = hps.train.all_in_mem
    
    if rank == 0:
        print(f"[DEBUG] Creating dataset (all_in_mem={all_in_mem})...")
    train_dataset = TextAudioSpeakerLoader(
        hps.data.training_files, hps, all_in_mem=all_in_mem)
    if rank == 0:
        print(f"[DEBUG] Dataset created, size={len(train_dataset)}")

    # Intel Arc A770 16GB + 64GB RAM 优化配置
    cpu_count = multiprocessing.cpu_count()
    
    if all_in_mem:
        # 数据全部在内存时，减少worker数量避免冗余复制
        num_workers = 0  # 改为0避免多进程问题
        prefetch_factor = None
        pin_memory = False  # 数据已在内存，不需要pin
        persistent_workers = False
    else:
        # 磁盘加载模式：优化数据预取
        # A770有16GB显存，可以使用较多的worker和prefetch
        num_workers = min(4, cpu_count // 2)  # 根据CPU核心数动态调整
        prefetch_factor = 2
        pin_memory = True  # 启用pin memory加速H2D传输
        persistent_workers = os.name != 'nt'  # Linux下启用persistent workers提高性能

    # 允许通过 config 覆盖数据加载参数（num_workers<0 / null 表示沿用上面的自动策略）
    _cfg_nw = getattr(hps.train, 'num_workers', -1)
    if _cfg_nw is not None and int(_cfg_nw) >= 0:
        num_workers = int(_cfg_nw)
    _cfg_pin = getattr(hps.train, 'pin_memory', None)
    if _cfg_pin is not None:
        pin_memory = bool(_cfg_pin)
    _cfg_pf = getattr(hps.train, 'prefetch_factor', None)
    if _cfg_pf is not None:
        prefetch_factor = int(_cfg_pf)
    train_shuffle = bool(getattr(hps.train, 'train_shuffle', False))

    if rank == 0:
        print(f"[DEBUG] Creating DataLoader (workers={num_workers}, shuffle={train_shuffle})...")
    # 训练数据加载器配置
    train_loader_kwargs = {
        'dataset': train_dataset,
        'num_workers': num_workers,
        'shuffle': train_shuffle,
        'pin_memory': pin_memory,
        'persistent_workers': persistent_workers if num_workers > 0 else False,
        'batch_size': hps.train.batch_size,
        'collate_fn': collate_fn
    }
    
    # 只在num_workers > 0且非all_in_mem时设置prefetch_factor
    if num_workers > 0 and prefetch_factor is not None:
        train_loader_kwargs['prefetch_factor'] = prefetch_factor

    train_loader = DataLoader(**train_loader_kwargs)
    if rank == 0:
        print(f"[DEBUG] DataLoader created")

    if rank == 0:
        eval_dataset = TextAudioSpeakerLoader(
            hps.data.validation_files, hps, all_in_mem=all_in_mem, vol_aug=False)
        eval_loader = DataLoader(
            eval_dataset,
            num_workers=1,
            shuffle=False,
            batch_size=1,
            pin_memory=False,
            persistent_workers=False,
            drop_last=False,
            collate_fn=collate_fn
        )

    # 根据设备类型将模型移动到对应设备
    if device_type == 'xpu':
        device = torch.device(f'xpu:{rank}')
        # 注意：torch.xpu.set_per_process_memory_fraction 在当前版本不可用
        # XPU 会自动管理显存，无需手动设置
    else:
        raise RuntimeError(f"Unsupported device type: {device_type}")

    net_g = SynthesizerTrn(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        **hps.model).to(device)
    net_d = CombinedDiscriminator(hps.model.use_spectral_norm).to(device)
    
    # XPU 优化：fused optimizer 在 BF16 下可能有 FP64 兼容性问题
    # 暂时禁用 fused，等待 PyTorch XPU 更新
    optim_g = torch.optim.AdamW(
        net_g.parameters(),
        hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps)
    optim_d = torch.optim.AdamW(
        net_d.parameters(),
        hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps)

    # 对于单GPU，不需要使用DDP包装
    if n_gpus > 1:
        if torch.xpu.is_available():
            net_g = DDP(net_g, device_ids=[rank])
            net_d = DDP(net_d, device_ids=[rank])
        else:
            net_g = DDP(net_g)
            net_d = DDP(net_d)
    # 如果是单GPU，直接使用原始模型

    # 续训时是否恢复优化器状态（从 config 读取，避免每次换模型都改代码）
    skip_optimizer = bool(getattr(hps.train, 'skip_optimizer', False))
    # 判别器优化器：当 D 为完整 CombinedDiscriminator(MPD+MSD) 且优化器状态与参数一一对应时，
    # 应保持 false 以恢复 Adam 动量；仅在加载"只含 MPD"的旧检查点时才需置为 true。
    skip_optimizer_d = bool(getattr(hps.train, 'skip_optimizer_d', False))

    # 使用安全加载函数替代原有的加载逻辑
    # 预置默认值，保证加载失败（全新训练）时下面的日志分支不会引用未定义变量
    learning_rate_g = float(hps.train.learning_rate)
    try:
        net_g, optim_g, learning_rate_g, epoch_str, global_step_g = safe_load_latest_checkpoint(
            hps.model_dir, "G_*.pth", net_g, optim_g, skip_optimizer,
            extra_dirs=[resume_dir_of(hps)]
        )
        # 判别器使用 skip_optimizer=True：
        # CombinedDiscriminator = MPD(旧) + MSD(新)，旧优化器状态缺少 MSD 参数
        # MPD 权重从检查点加载，MSD 随机初始化，优化器从头开始
        net_d, optim_d, learning_rate_d, epoch_str_d, global_step_d = safe_load_latest_checkpoint(
            hps.model_dir, "D_*.pth", net_d, optim_d, skip_optimizer_d,
            extra_dirs=[resume_dir_of(hps)]
        )

        # 确保两个模型的epoch_str和global_step一致
        epoch_str = max(epoch_str, epoch_str_d, 1)

        # 如果global_step_g和global_step_d都大于0，使用较大的那个
        if global_step_g > 0 and global_step_d > 0:
            global_step = max(global_step_g, global_step_d)
        elif global_step_g > 0:
            global_step = global_step_g
        elif global_step_d > 0:
            global_step = global_step_d
        else:
            global_step = 0

    except Exception as e:
        print(f"Error during checkpoint loading: {str(e)}")
        epoch_str = 1
        global_step = 0

    if skip_optimizer:
        epoch_str = 1
        global_step = 0

    if rank == 0:
        print(f"[DEBUG] Checkpoint loaded. epoch_str={epoch_str}, global_step={global_step}")

    # 学习率现在完全由 global_step 经 compute_lr() 解析给出（见文件顶部），
    # 因此不需要 ExponentialLR，也不需要续训后"修正 LR"的补丁：
    # 只要 global_step 正确，续训第一步的 LR 就是正确值。
    if global_step > 0 and not skip_optimizer:
        old_lr = float(learning_rate_g)
        if abs(hps.train.learning_rate - old_lr) > 1e-12 and rank == 0:
            print(f"[LR] config learning_rate changed "
                  f"({old_lr:.2e} -> {hps.train.learning_rate:.2e}); "
                  f"the schedule will be recomputed from the new base value")
    lr_g, lr_d = apply_lr(optim_g, optim_d, hps, global_step)
    if rank == 0:
        # 同时写入 train.log：后期做进度分析时只看日志文件也能确认本次运行
        # 实际采用的 LR 调度与检查点保留策略。
        msg_lr = (f"[LR] schedule={cfg(hps.train, 'lr_schedule', 'cosine')} "
                  f"step={global_step} lr_g={lr_g:.3e} lr_d={lr_d:.3e}")
        msg_ckpt = f"[CKPT] {describe_ckpt_policy(hps)}"
        print(msg_lr)
        print(msg_ckpt)
        logger.info(msg_lr)
        logger.info(msg_ckpt)
        print(f"[DEBUG] Setting up GradScaler...")

    # 根据设备类型创建GradScaler
    if device_type == 'xpu':
        scaler = GradScaler(device_type, enabled=hps.train.fp16_run)
    else:
        # CPU模式下不使用GradScaler
        scaler = GradScaler("cpu", enabled=False)

    if rank == 0:
        print(f"[DEBUG] GradScaler created (fp16_run={hps.train.fp16_run})")
        print(f"[DEBUG] Starting training loop (epoch {epoch_str} to {hps.train.epochs})...")
        sys.stdout.flush()

    for epoch in range(epoch_str, hps.train.epochs + 1):
        # 学习率按 step 调度（含线性 warmup），在 train_and_evaluate 内每步设置。
        if rank == 0:
            train_and_evaluate(rank, epoch, hps, [net_g, net_d], [optim_g, optim_d], scaler,
                               [train_loader, eval_loader], logger, [writer, writer_eval], device_type)
        else:
            train_and_evaluate(rank, epoch, hps, [net_g, net_d], [optim_g, optim_d], scaler,
                               [train_loader, None], None, None, device_type)

        # 优雅停机：train_and_evaluate 已在步内保存好 resume 状态并返回
        if _STOP["requested"]:
            if rank == 0:
                logger.info(f"====> Graceful stop ({_STOP['reason']}) at "
                            f"global_step={global_step}. Resume state was written "
                            f"outside logs/.")
                try:
                    writer.flush()
                    writer.close()
                    writer_eval.flush()
                    writer_eval.close()
                except Exception as _e:
                    logger.info(f"[WARN] failed to close writers: {_e}")
            break

        # 达到 max_steps 后停止训练。
        max_steps = int(getattr(hps.train, 'max_steps', 0) or 0)
        if max_steps > 0 and global_step >= max_steps:
            if rank == 0:
                logger.info(f"====> Reached max_steps={max_steps} (global_step={global_step}). Stop training.")
                try:
                    writer.flush()
                    writer.close()
                    writer_eval.flush()
                    writer_eval.close()
                except Exception as _e:
                    logger.info(f"[WARN] failed to close writers: {_e}")
            break


def train_and_evaluate(rank, epoch, hps, nets, optims, scaler, loaders, logger, writers, device_type):
    net_g, net_d = nets
    optim_g, optim_d = optims
    train_loader, eval_loader = loaders
    if writers is not None:
        writer, writer_eval = writers

    half_type = torch.bfloat16 if hps.train.half_type == "bf16" else torch.float16

    max_steps = int(getattr(hps.train, 'max_steps', 0) or 0)
    # 梯度裁剪日志的节流间隔与告警倍数（从 config 读取）
    _GRAD_REPORT["interval"] = int(getattr(hps.train, 'grad_warn_interval', 1000) or 1000)
    _GRAD_REPORT["ratio"] = float(getattr(hps.train, 'grad_warn_ratio', 10.0) or 10.0)

    # Intel XPU BF16 优化：BF16 不需要 GradScaler（数值范围与FP32相同）
    # BF16: ±3.4×10³⁸ vs FP16: ±6.5×10⁴
    use_grad_scaler = hps.train.fp16_run and half_type != torch.bfloat16
    
    if rank == 0 and hps.train.fp16_run and not use_grad_scaler:
        print("[OPTIMIZATION] BF16 mode detected - GradScaler disabled (not needed for BF16)")
        print("[OPTIMIZATION] BF16 has same exponent range as FP32, no gradient underflow risk")

    # 根据设备类型获取device
    if device_type == 'xpu':
        device = torch.device(f'xpu:{rank}')
    else:
        raise RuntimeError(f"Unsupported device type: {device_type}")

    # 多分辨率 STFT 损失：补上 log-mel L1 看不到的相位/细节成分。
    # c_stft = 0 时完全关闭，行为与旧版一致。
    # 注意：必须在上面的 `device` 赋值之后创建，否则 .to(device) 会 NameError。
    c_stft = float(cfg(hps.train, 'c_stft', 0.0) or 0.0)
    stft_resolutions = cfg(hps.train, 'stft_resolutions', None)
    stft_criterion = None
    if c_stft > 0:
        if stft_resolutions:
            resolutions = [tuple(int(x) for x in r) for r in stft_resolutions]
        else:
            resolutions = list(DEFAULT_RESOLUTIONS)
        stft_criterion = MultiResolutionSTFTLoss(resolutions).to(device)
        # 只在第一个 epoch 打印，避免每轮重复刷屏
        if epoch == 1 and rank == 0:
            msg_stft = (f"[STFT] multi-resolution STFT loss enabled, "
                        f"c_stft={c_stft}, {len(resolutions)} resolutions={resolutions}")
            print(msg_stft)
            if logger is not None:
                logger.info(msg_stft)

    # 在第一个epoch打印性能提示
    if epoch == 1 and rank == 0:
        print_xpu_performance_tips(rank, hps, device)
        # 验证模型确实在 XPU 上
        print("\n[DIAGNOSTIC] Verifying XPU execution:")
        print(f"  net_g device: {next(net_g.parameters()).device}")
        print(f"  net_d device: {next(net_d.parameters()).device}")
        print(f"  Expected: xpu:{rank}")
        # 关键断言：确保模型在 XPU 上
        assert str(next(net_g.parameters()).device).startswith('xpu'), \
            f"CRITICAL: net_g is on {next(net_g.parameters()).device}, expected XPU!"
        assert str(next(net_d.parameters()).device).startswith('xpu'), \
            f"CRITICAL: net_d is on {next(net_d.parameters()).device}, expected XPU!"
        print("  ✓ Model parameters on XPU")
        # 验证显存使用：阈值必须由实际参数量推出。
        # 原来用固定 500MB，而模型刚 .to(device) 后分配器尚未增长，
        # 这一步几乎必然低于 500MB，于是每轮训练都会打出一条误导性的
        # "model may not be training"。改为与参数字节数比较。
        torch.xpu.synchronize(device)
        mem_mb = torch.xpu.memory_allocated(device) / 1024 / 1024
        expected_mb = sum(p.numel() * p.element_size()
                          for p in list(net_g.parameters()) + list(net_d.parameters())
                          ) / 1024 / 1024
        print(f"  XPU memory allocated: {mem_mb:.0f} MB "
              f"(parameters alone = {expected_mb:.0f} MB)")
        if mem_mb < 0.5 * expected_mb:
            print(f"  ⚠️ WARNING: only {mem_mb:.0f} MB allocated but parameters need "
                  f"{expected_mb:.0f} MB - part of the model may not be on XPU!")
        print("  ✓ XPU verification complete\n")

    # train_loader.batch_sampler.set_epoch(epoch)
    global global_step

    net_g.train()
    net_d.train()

    # 获取梯度累积步数，以模拟更大的批次大小
    grad_accumulation_steps = getattr(hps.train, 'grad_accumulation_steps', 1)

    for batch_idx, items in enumerate(train_loader):
        c, f0, spec, y, spk, lengths, uv, volume = items

        # Intel XPU 优化：批量数据传输，减少PCIe传输次数
        if device_type == 'xpu':
            device = torch.device(f'xpu:{rank}')
            # 使用非阻塞传输重叠计算和数据传输
            g = spk.to(device, non_blocking=True)
            spec = spec.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            c = c.to(device, non_blocking=True)
            f0 = f0.to(device, non_blocking=True)
            uv = uv.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            volume = volume.to(device, non_blocking=True) if volume is not None else None
            
            # XPU 优化：仅在日志记录间隔同步，减少不必要的 stall
            if global_step % hps.train.log_interval == 0:
                torch.xpu.synchronize(device)
        else:
            raise RuntimeError(f"Unsupported device type: {device_type}")
        
        # 预计算 mel 谱（在GPU上进行）
        mel = spec_to_mel_torch(
            spec,
            hps.data.filter_length,
            hps.data.n_mel_channels,
            hps.data.sampling_rate,
            hps.data.mel_fmin,
            hps.data.mel_fmax)

        # Discriminator training
        y_hat, ids_slice, z_mask, \
            (z, z_p, m_p, logs_p, m_q, logs_q), pred_lf0, norm_lf0, lf0 = net_g(c, f0, uv, spec, g=g, c_lengths=lengths,
                                                                                spec_lengths=lengths, vol=volume)

        y_mel = commons.slice_segments(
            mel, ids_slice, hps.train.segment_size // hps.data.hop_length)
        y_hat_mel = mel_spectrogram_torch(
            y_hat.squeeze(1),
            hps.data.filter_length,
            hps.data.n_mel_channels,
            hps.data.sampling_rate,
            hps.data.hop_length,
            hps.data.win_length,
            hps.data.mel_fmin,
            hps.data.mel_fmax
        )
        y = commons.slice_segments(
            y, ids_slice * hps.data.hop_length, hps.train.segment_size)  # slice

        # Discriminator
        y_d_hat_r, y_d_hat_g, _, _ = net_d(y, y_hat.detach())

        with autocast(device_type=device_type, enabled=hps.train.fp16_run, dtype=half_type):
            with autocast(device_type=device_type, enabled=False, dtype=half_type):
                loss_disc, losses_disc_r, losses_disc_g = discriminator_loss(
                    y_d_hat_r, y_d_hat_g)
                loss_disc_all = loss_disc / grad_accumulation_steps

        # 修复：zero_grad 必须在 backward 之前，清理上一轮 G 步残留的判别器梯度
        # 原位置在 optim_d.step() 之后导致残留 G 梯度污染本轮 D 梯度
        if (batch_idx) % grad_accumulation_steps == 0:
            optim_d.zero_grad()

        # Discriminator backward (梯度累积)
        if use_grad_scaler:
            scaler.scale(loss_disc_all).backward()
        else:
            loss_disc_all.backward()

        # 只在累积的最后一步更新参数
        if (batch_idx + 1) % grad_accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
            if use_grad_scaler:
                try:
                    scaler.unscale_(optim_d)
                except RuntimeError as e:
                    if "fp64" in str(e):
                        print(f"Warning: FP64 aspect error during unscale, skipping: {e}")
                    else:
                        raise e
                grad_clip_value_d = float(cfg(hps.train, 'grad_clip_d',
                                              cfg(hps.train, 'grad_clip', 5.0)))
                # 先计算裁剪前的梯度范数用于监控
                grad_norm_d_before_clip = torch.nn.utils.clip_grad_norm_(net_d.parameters(), float('inf'))
                # 再进行实际的梯度裁剪
                grad_norm_d = torch.nn.utils.clip_grad_norm_(net_d.parameters(), grad_clip_value_d)
                scaler.step(optim_d)
                scaler.update()
            else:
                grad_clip_value_d = float(cfg(hps.train, 'grad_clip_d',
                                              cfg(hps.train, 'grad_clip', 5.0)))
                # 先计算裁剪前的梯度范数用于监控
                grad_norm_d_before_clip = torch.nn.utils.clip_grad_norm_(net_d.parameters(), float('inf'))
                # 再进行实际的梯度裁剪
                grad_norm_d = torch.nn.utils.clip_grad_norm_(net_d.parameters(), grad_clip_value_d)
                optim_d.step()

        # Generator
        y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y, y_hat)
        with autocast(device_type=device_type, enabled=hps.train.fp16_run, dtype=half_type):
            with autocast(device_type=device_type, enabled=False, dtype=half_type):
                loss_mel = F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel
                loss_kl = kl_loss(z_p, logs_q, m_p, logs_p,
                                      z_mask) * hps.train.c_kl
                # 添加c_fm权重控制
                c_fm = float(cfg(hps.train, 'c_fm', 1.0))
                loss_fm = feature_loss(fmap_r, fmap_g) * c_fm
                loss_gen, losses_gen = generator_loss(y_d_hat_g)

                # 修改：检查模型是否被DDP包装
                if hasattr(net_g, 'module'):
                    # DDP包装的模型
                    use_automatic_f0_prediction = net_g.module.use_automatic_f0_prediction
                else:
                    # 原始模型
                    use_automatic_f0_prediction = net_g.use_automatic_f0_prediction

                # F0 损失只在浊音帧上有定义：清音帧的 lf0 恒为 0（f0=0），
                # 把它们的 MSE 计入等于强迫解码器在静音处输出 0，属于人为约束。
                if use_automatic_f0_prediction:
                    lf0_mask = (uv > 0).to(pred_lf0.dtype).unsqueeze(1)
                    lf0_denom = lf0_mask.sum().clamp_min(1.0)
                    loss_lf0 = (((pred_lf0 - lf0) ** 2) * lf0_mask).sum() / lf0_denom
                else:
                    loss_lf0 = 0.0
                loss_lf0 = loss_lf0 * float(cfg(hps.train, 'c_lf0', 1.0))

                # ── 多分辨率 STFT 损失 ────────────────────────────────
                # y / y_hat 都是 [B, 1, segment_size]，已在上面按 ids_slice 对齐。
                # 该损失在 log-mel L1 饱和之后仍能提供有效梯度。
                if stft_criterion is not None:
                    loss_stft, stft_parts = stft_criterion(y_hat, y)
                    loss_stft = loss_stft * c_stft
                else:
                    loss_stft, stft_parts = 0.0, []

                loss_gen_all = (loss_gen + loss_fm + loss_mel +
                                loss_kl + loss_lf0 + loss_stft) / grad_accumulation_steps

        # Generator backward (梯度累积)
        if use_grad_scaler:
            scaler.scale(loss_gen_all).backward()
        else:
            loss_gen_all.backward()

        # 只在累积的最后一步更新参数
        if (batch_idx + 1) % grad_accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
            if use_grad_scaler:
                try:
                    scaler.unscale_(optim_g)
                except RuntimeError as e:
                    if "fp64" in str(e):
                        print(f"Warning: FP64 aspect error during unscale, skipping: {e}")
                    else:
                        raise e
                grad_clip_value_g = float(cfg(hps.train, 'grad_clip_g',
                                              cfg(hps.train, 'grad_clip', 1.0)))
                # 先计算裁剪前的梯度范数用于监控
                grad_norm_g_before_clip = torch.nn.utils.clip_grad_norm_(net_g.parameters(), float('inf'))
                # 再进行实际的梯度裁剪
                grad_norm_g = torch.nn.utils.clip_grad_norm_(net_g.parameters(), grad_clip_value_g)
                
                # 梯度裁剪监控（节流上报，避免每步刷屏）
                _report_grad_clip(global_step, float(grad_norm_g_before_clip), float(grad_clip_value_g))
                scaler.step(optim_g)
                scaler.update()
            else:
                grad_clip_value_g = float(cfg(hps.train, 'grad_clip_g',
                                              cfg(hps.train, 'grad_clip', 1.0)))
                # 先计算裁剪前的梯度范数用于监控
                grad_norm_g_before_clip = torch.nn.utils.clip_grad_norm_(net_g.parameters(), float('inf'))
                # 再进行实际的梯度裁剪
                grad_norm_g = torch.nn.utils.clip_grad_norm_(net_g.parameters(), grad_clip_value_g)
                
                # 梯度裁剪监控（节流上报，避免每步刷屏）
                _report_grad_clip(global_step, float(grad_norm_g_before_clip), float(grad_clip_value_g))
                optim_g.step()
            optim_g.zero_grad()

        # 梯度累积：只有在累积步数的最后一步才进行日志和验证
        if (batch_idx + 1) % grad_accumulation_steps != 0 and (batch_idx + 1) != len(train_loader):
            continue

        if rank == 0:
            if global_step % hps.train.log_interval == 0:
                lr = optim_g.param_groups[0]['lr']
                losses = [loss_disc, loss_gen, loss_fm, loss_mel, loss_kl,
                          torch.as_tensor(loss_stft)]

                # 检查是否有任何损失值为nan
                for i, loss in enumerate(losses):
                    if torch.isnan(loss):
                        raise ValueError(
                            f' [x] NaN loss detected at step {global_step} in loss {i}: {losses[i]}')

                reference_loss = 0
                for i in losses:
                    reference_loss += i
                logger.info('Train Epoch: {} [{:.0f}%]'.format(
                    epoch,
                    100. * batch_idx / len(train_loader)))
                logger.info(
                    f"Losses: {[x.item() for x in losses]}, step: {global_step}, lr: {lr}, reference_loss: {reference_loss}")

                scalar_dict = {"loss/g/total": loss_gen_all * grad_accumulation_steps, "loss/d/total": loss_disc_all * grad_accumulation_steps, "learning_rate": lr,
                               "grad_norm_d": grad_norm_d, "grad_norm_g": grad_norm_g}
                scalar_dict.update({"loss/g/fm": loss_fm, "loss/g/mel": loss_mel, "loss/g/kl": loss_kl,
                                    "loss/g/lf0": loss_lf0, "loss/g/stft": loss_stft})
                # 逐分辨率的 STFT 分量（spectral convergence / log-magnitude）
                if stft_parts:
                    res_scales = (getattr(hps.train, 'stft_resolutions', None)
                                  or list(DEFAULT_RESOLUTIONS))
                    for (sc, lm), res in zip(stft_parts, res_scales):
                        n_fft = res[0]
                        scalar_dict[f"stft/{n_fft}/sc"] = sc
                        scalar_dict[f"stft/{n_fft}/logmag"] = lm
                if stft_criterion is not None:
                    scalar_dict["loss/g/stft_raw"] = loss_stft / max(c_stft, 1e-12)

                # scalar_dict.update({"loss/g/{}".format(i): v for i, v in enumerate(losses_gen)})
                # scalar_dict.update({"loss/d_r/{}".format(i): v for i, v in enumerate(losses_disc_r)})
                # scalar_dict.update({"loss/d_g/{}".format(i): v for i, v in enumerate(losses_disc_g)})
                image_dict = {
                    "slice/mel_org": utils.plot_spectrogram_to_numpy(y_mel[0].data.cpu().numpy()),
                    "slice/mel_gen": utils.plot_spectrogram_to_numpy(y_hat_mel[0].data.cpu().numpy()),
                    "all/mel": utils.plot_spectrogram_to_numpy(mel[0].data.cpu().numpy())
                }

                # 修改：同样检查模型是否被DDP包装
                if hasattr(net_g, 'module'):
                    use_automatic_f0_prediction = net_g.module.use_automatic_f0_prediction
                else:
                    use_automatic_f0_prediction = net_g.use_automatic_f0_prediction

                if use_automatic_f0_prediction:
                    image_dict.update({
                        "all/lf0": utils.plot_data_to_numpy(lf0[0, 0, :].cpu().numpy(),
                                                            pred_lf0[0, 0, :].detach().cpu().numpy()),
                        "all/norm_lf0": utils.plot_data_to_numpy(lf0[0, 0, :].cpu().numpy(),
                                                                 norm_lf0[0, 0, :].detach().cpu().numpy())
                    })

                utils.summarize(
                    writer=writer,
                    global_step=global_step,
                    images=image_dict,
                    scalars=scalar_dict
                )

                # Intel XPU 稳定性优化：定期清理显存缓存，
                # 缓解长时间满载训练导致的显存碎片积累与 DEVICE_LOST(UR_RESULT_ERROR_DEVICE_LOST)
                if device_type == 'xpu':
                    torch.xpu.empty_cache()

            if global_step % hps.train.eval_interval == 0:
                # 再次检查损失是否为nan，确保在保存检查点之前没有nan
                losses = [loss_disc, loss_gen, loss_fm, loss_mel, loss_kl,
                          torch.as_tensor(loss_stft)]
                has_nan = False
                for i, loss in enumerate(losses):
                    if torch.isnan(loss):
                        print(
                            f' [!] Skipping checkpoint save due to NaN in loss {i}: {losses[i]} at step {global_step}')
                        has_nan = True
                        break

                if not has_nan:
                    evaluate(hps, net_g, eval_loader, writer_eval, device_type)
                    utils.save_checkpoint(
                        net_g, optim_g, hps.train.learning_rate, epoch,
                        os.path.join(hps.model_dir, "G_{}.pth".format(global_step)),
                        extra={'global_step': global_step})
                    utils.save_checkpoint(
                        net_d, optim_d, hps.train.learning_rate, epoch,
                        os.path.join(hps.model_dir, "D_{}.pth".format(global_step)),
                        extra={'global_step': global_step})
                    report_ckpt_disk(hps, global_step, rank)
                    # 正式 checkpoint 已经追上，临时续训状态可以删了
                    prune_resume_state(hps, global_step)
                    keep_ckpts = int(cfg(hps.train, 'keep_ckpts', 0) or 0)
                    if keep_ckpts > 0:
                        utils.clean_checkpoints(
                            path_to_models=hps.model_dir, n_ckpts_to_keep=keep_ckpts, sort_by_time=True)
                else:
                    # 抛出异常以停止训练
                    raise ValueError(
                        ' [x] NaN loss detected, stopping training')

        global_step += 1

        # 学习率是 global_step 的解析函数（余弦退火 + 线性 warmup），
        # 每步重算即可，续训时自动对齐，无需额外状态。
        lr_g, lr_d = apply_lr(optim_g, optim_d, hps, global_step)
        if rank == 0 and global_step % int(hps.train.log_interval) == 0:
            logger.info(f"[LR] step {global_step}: lr_g={lr_g:.3e} lr_d={lr_d:.3e}")

        # ── 优雅停机 ──────────────────────────────────────────────────
        # 只在**当前优化步完整结束之后**处理，保证保存下来的模型/优化器状态
        # 对应一个确定的 global_step。状态写到 logs/ 之外的 resume_state/，
        # 不算作最终结果；logs/ 里的正式 checkpoint 节奏完全不变。
        stop_reason = stop_requested(hps)
        if stop_reason:
            if rank == 0:
                logger.info(f"[STOP] {stop_reason} -> saving resume state at "
                            f"step {global_step}")
                gp, dp = save_resume_state(net_g, net_d, optim_g, optim_d,
                                           hps, global_step, epoch)
                logger.info(f"[STOP] resume state written to {gp} / {dp} "
                            f"(outside logs/; not a final result)")
                sf = stop_file_of(hps)
                if os.path.exists(sf):
                    try:
                        os.remove(sf)
                    except OSError:
                        pass
                for w in (writer, writer_eval):
                    try:
                        if w is not None:
                            w.flush()
                    except Exception:
                        pass
            return

        # 达到 max_steps 时保存最终检查点并结束本轮（由 run() 的 epoch 循环 break 退出）
        if max_steps > 0 and global_step >= max_steps:
            if rank == 0:
                logger.info(
                    f"====> Reached max_steps={max_steps}. Saving final checkpoint "
                    f"G_{global_step}.pth / D_{global_step}.pth")
                utils.save_checkpoint(
                    net_g, optim_g, hps.train.learning_rate, epoch,
                    os.path.join(hps.model_dir, "G_{}.pth".format(global_step)),
                    extra={'global_step': global_step})
                utils.save_checkpoint(
                    net_d, optim_d, hps.train.learning_rate, epoch,
                    os.path.join(hps.model_dir, "D_{}.pth".format(global_step)),
                    extra={'global_step': global_step})
                report_ckpt_disk(hps, global_step, rank)
                prune_resume_state(hps, global_step)
            return

    if rank == 0:
        global start_time
        now = time.time()
        durtaion = format(now - start_time, '.2f')
        logger.info(f'====> Epoch: {epoch}, cost {durtaion} s')
        start_time = now


def evaluate(hps, generator, eval_loader, writer_eval, device_type):
    generator.eval()
    image_dict = {}
    audio_dict = {}
    with torch.no_grad():
        half_type = torch.bfloat16 if hps.train.half_type == "bf16" else torch.float16
        for batch_idx, items in enumerate(eval_loader):
            c, f0, spec, y, spk, _, uv, volume = items

            # 根据设备类型将数据移动到对应设备
            if device_type == 'xpu':
                device = torch.device('xpu:0')
            else:
                raise RuntimeError(f"Unsupported device type: {device_type}")

            g = spk[:1].to(device)
            spec, y = spec[:1].to(device), y[:1].to(device)
            c = c[:1].to(device)
            f0 = f0[:1].to(device)
            uv = uv[:1].to(device)
            if volume is not None:
                volume = volume[:1].to(device)
            mel = spec_to_mel_torch(
                spec,
                hps.data.filter_length,
                hps.data.n_mel_channels,
                hps.data.sampling_rate,
                hps.data.mel_fmin,
                hps.data.mel_fmax)

            # 修改：检查模型是否被DDP包装
            if hasattr(generator, 'module'):
                # DDP包装的模型
                y_hat, _ = generator.module.infer(c, f0, uv, g=g, vol=volume)
            else:
                # 原始模型
                y_hat, _ = generator.infer(c, f0, uv, g=g, vol=volume)

            # 使用正确的设备类型进行autocast
            with autocast(device_type=device_type, enabled=False, dtype=half_type):
                y_hat_mel = mel_spectrogram_torch(
                    y_hat.squeeze(1).float(),
                    hps.data.filter_length,
                    hps.data.n_mel_channels,
                    hps.data.sampling_rate,
                    hps.data.hop_length,
                    hps.data.win_length,
                    hps.data.mel_fmin,
                    hps.data.mel_fmax
                )

            audio_dict.update({
                f"gen/audio_{batch_idx}": y_hat[0],
                f"gt/audio_{batch_idx}": y[0]
            })
        image_dict.update({
            "gen/mel": utils.plot_spectrogram_to_numpy(y_hat_mel[0].cpu().numpy()),
            "gt/mel": utils.plot_spectrogram_to_numpy(mel[0].cpu().numpy())
        })
    utils.summarize(
        writer=writer_eval,
        global_step=global_step,
        images=image_dict,
        audios=audio_dict,
        audio_sampling_rate=hps.data.sampling_rate
    )
    generator.train()


def print_xpu_performance_tips(rank, hps, device):
    """打印Intel XPU性能优化提示"""
    if rank == 0:
        print("\n" + "=" * 70)
        print("Intel Arc A770 16GB Training Optimization Tips")
        print("=" * 70)
        print(f"✓ Data Loading: {'all_in_mem' if hps.train.all_in_mem else 'disk-based'} mode")
        print(f"✓ Mixed Precision: {hps.train.half_type if hps.train.fp16_run else 'disabled'}")
        print(f"✓ Batch Size: {hps.train.batch_size}")
        
        # 显存使用情况
        try:
            mem_allocated = torch.xpu.memory_allocated(device) / 1024**3
            mem_reserved = torch.xpu.memory_reserved(device) / 1024**3
            print(f"✓ XPU Memory: {mem_allocated:.2f}GB allocated, {mem_reserved:.2f}GB reserved")
        except:
            pass
        
        print("\nPerformance Recommendations:")
        print("  • For 16GB VRAM: batch_size 8-16 is optimal")
        print("  • Use BF16 for better stability on Intel XPU")
        print("  • Enable all_in_mem if dataset < 64GB RAM")
        print("  • Monitor with: intel_gpu_top -J")
        print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
