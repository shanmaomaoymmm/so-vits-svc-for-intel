# 训练配置 v2 变更说明

面向本次「主模型从零重训」。扩散模型 `logs/44k/diffusion/model_188000.pt` 保留不动。

每条变更都标注了**依据**（来自上一轮 170k 步训练日志与音频实测），以及**训练时需要盯什么**。

---

## 1. 新增：多分辨率 STFT 损失（本次最主要的改动）

**文件**：`modules/stft_loss.py`（新增）、`train.py`

**依据**：上一轮的生成目标只有

```
L1(log-mel(y), log-mel(y_hat)) × 45
```

TensorBoard 显示它**已经饱和**：`loss/g/mel` 在 20k 步就到 25.1，之后 150k 步只再降 8.6%
（20.10 @170k），滞后 1 自相关 ρ₁ = +0.888（平滑缓慢下滑，不是震荡）。
换算成未加权的 raw L1 ≈ 0.447，而实测「同一条音频 +0.001 白噪声」的 log-mel L1 就是 0.572
—— 也就是说波形层面仍有明显失真，但这个目标函数已经提不出有效梯度了。

原因是 log-mel 是 80 维、86 Hz 帧率的强压缩表示，对相位和高频细节近乎不敏感。

**改动**：加入 Parallel WaveGAN 式的 4 分辨率 STFT 损失（2048/1024/512/256），
每分辨率含 spectral convergence 与 log-magnitude L1 两项，在 FP32 下计算。
权重 `c_stft = 4.0`，同时 `c_mel` 由 45 降到 30（把一部分话语权从饱和的 mel 转移给谱损失）。

**权重怎么定的**：实测真实语料上，不同语句之间的 MR-STFT ≈ 3.64（"完全错"的量级），
同一条 +1e-3 噪声 ≈ 1.58，+1e-5 ≈ 0.12。取 `c_stft = 4` 时该贡献在收敛期约为 1–6，
与对抗损失的 O(1) 量级可比但不压倒性。

**训练时看什么**：
- 新增 `loss/g/stft`、`loss/g/stft_raw`、`stft/{2048,1024,512,256}/{sc,logmag}`
- 期望 `loss/g/stft_raw` 稳定下降到 **0.3–0.6** 区间（对照：不同语句 3.64）
- 若 `loss/g/stft_raw` 停在 1.5 以上不降，说明 `c_stft` 需要加大

---

## 2. 修复：学习率调度会随 `max_steps` 一起崩

**文件**：`train.py`（新增 `compute_lr` / `apply_lr`）、`configs/config.json`

**依据**：原实现是 `ExponentialLR(0.985)` 每 1000 步乘一次。实测上一轮到 170k 步时
LR 已从 1e-4 降到 **7.66e-6**（13 倍衰减）。而配置里 `max_steps` 已被改成 1,000,000：

| 步数 | 旧调度 LR |
|---|---|
| 170k | 7.66e-06 |
| 300k | 1.07e-06 |
| 500k | **5.23e-08** |
| 1M | **2.73e-11** |

也就是说训练超过约 40 万步后学习率实际归零。

**改动**：改成**以训练总步数为周期的余弦退火 + 线性 warmup**，LR 是 `global_step` 的纯函数。
好处之一是续训无需任何"修正 LR"补丁（旧代码有一段专门修这个，已删除），
`global_step` 正确则 LR 自动正确。

```
lr_schedule: "cosine"
warmup_steps: 2000
lr_min_ratio: 0.05       # 最低降到 5% × lr_max = 5e-6，不会归零
lr_horizon_steps: 0      # 0 = 跟随 max_steps
```

`lr_decay` / `lr_decay_steps` 仅作为非 cosine 时的兜底保留。

**训练时看什么**：`learning_rate` 曲线应为「2k 步线性升到 1e-4 → 平滑余弦下降到 5e-6」。

---

## 3. 新增：判别器单独的更低学习率（TTUR）

**文件**：`train.py`、`configs/config.json` → `lr_ratio_d: 0.5`

**依据**：上一轮

| 区间 | `loss/d/total` | `loss/g/fm` |
|---|---|---|
| 0–20k | 2.659 | 4.79 |
| 20k–60k | **2.226**（最低点） | 5.79 |
| 60k–100k | 2.349 | 5.66 |
| 100k–140k | 2.424 | 5.67 |
| 140k–170k | **2.425** | **5.77** |

`loss/d` 在 20k 步触底后**单调上升**，`loss/g/fm` 同期从 0.83 升到 5.8 —— 判别器在博弈中
持续变强，生成器被压制。让 D 走得更慢是稳定对抗训练的标准做法（TTUR）。

**训练时看什么**：`loss/d/total` 应基本平稳而非单调上升；`loss/g/fm` 不应再一路涨到 5 以上。
如果仍然失衡，下一步的选项是给判别器加 R1 梯度惩罚（未启用，会增加约一倍的 D 计算量）。

---

## 4. 修复：`init_weights` 从不初始化 bias

**文件**：`modules/commons.py`

**依据**：实测量化确认——`Conv1d` 的 `bias` 经 `init_weights` 后**完全不变**，仍是
PyTorch 默认的 `U(-1/√fan_in, 1/√fan_in)`。上游 VITS / HiFi-GAN 是置零的。
另外 `Generator.conv_pre` 从未被 apply `init_weights`，所以相邻层的初始化口径本来就不一致。

**改动**：权重仍为 `N(0, 0.01²)`，bias 置零（含 depthwise-separable 的两个子卷积）。

---

## 5. 修复：`normalize_f0` 的统计口径

**文件**：`utils.py`

**依据**：原实现用 `uv` 加权求均值，并在 `uv_sum == 0` 时把它替换成哨兵值 **9999**，
导致全清音片段得到 `means ≈ 0`（等于不居中）。另外 F0 预测器的 `uv` 由 `f0 > threshold`
反推、`f0` 又经过插值，两者可能不一致，`uv=1 & f0=0` 的帧会把均值拉低。

**改动**：掩码改为 `(uv > 0) & (f0 > 0)`，分母 `clamp_min(1.0)`；
同时兼容 `uv` 为 `[B,T]`（`models.py` 实际传入）和 `[B,1,T]` 两种形状
——原写法在 `[B,T]` 时会广播成 `[B,B,T]`，这是个潜在的形状陷阱。

另外把 `exit(0)` 换成抛异常（静默退出会让训练"莫名其妙没了"）。

---

## 6. 修复：检查点形状不匹配会静默降级

**文件**：`utils.py`

**依据**：实测复现——把某个张量的形状改掉（模拟 `harmonic_num 16→8`）后，
`utils.load_checkpoint` **正常返回**，只打一行
"`xxx is not in the checkpoint`"，然后把**随机初始化**的张量留在模型里，
得到一个部分随机的模型而不会失败。

**改动**：形状不匹配 → 直接 `RuntimeError`，报出两边的形状。
缺失键仍容忍（`enc_q` / `emb_g` 在预训练权重里本来就没有）。

**这一条对本次训练无行为影响**，但日后任何结构改动都靠它兜底。

---

## 7. 修复：全新训练启动时的误导性异常

**文件**：`train.py`

**依据**：`safe_load_latest_checkpoint` 在找不到 checkpoint 时返回 **4** 个值，
而调用方解包 **5** 个 → 抛 `ValueError` → 落进 `except` 分支，打印
"Error during checkpoint loading"，看起来像加载失败。`logs/44k` 刚被清空，必然命中。

**改动**：返回 5 个值，并打印 "starting from scratch"。

---

## 8. 前置修正：transformer flow 的因果掩码（当前配置未启用）

**文件**：`modules/attentions.py`

**依据**：`FFT` 在 `isflow=True` 时是 **flow 的耦合网络**，但 `forward` 硬编码了
`commons.subsequent_mask`（下三角因果掩码）。因果注意力会让耦合映射不可逆，
而 `TransformerCouplingLayer` 又按 `mean_only` 假定 `det J == 1`，两者矛盾。

**改动**：仅在 `isflow=True` 时改用双向 padding 掩码，FFN 同步设为非因果。
`configs/config.json` 里 `use_transformer_flow: false`，所以**本次训练行为不变**；
已验证该开关为 true/false 时模型都能构建且 flow 往返误差为 0。

---

## 9. 配置中其余调整

| 键 | 旧 | 新 | 理由 |
|---|---|---|---|
| `c_mel` | 45 | 30 | 给 STFT 损失让出权重（见 §1） |
| `max_steps` | 1,000,000 | 300,000 | 见下方时间估算；余弦周期跟随此值 |
| `keep_ckpts` | 0 | **0（保持全量保留）** | 见 §9.1；旧配置本来就是 0，本次仅补上磁盘监控 |
| `train_shuffle` | false | true | 旧配置整个训练固定同一遍历顺序 |
| `vol_aug` | false | true | 模型启用了 `vol_embedding`，但不做音量增强时 volume 恒等于真实响度，embedding 可以走捷径而不必学习解耦 |
| `warmup_epochs` | 0 | 0（保留） | 已被 step 级 warmup 取代，该键不再参与调度 |

### 时间估算

上一轮实测 **6.54 秒/步**（step 0→170200 的 wall time 差 / 步数，batch 12，A770）。
本轮在真机 XPU 上做了**增量归因**（同一进程、预热后计时，8 个 batch × batch 12）：

| 配置 | s/步 | 相对基线 |
|---|---|---|
| `vol_aug=False, c_stft=0`（= 旧运行） | 3.45 | — |
| `vol_aug=False, c_stft=4` | 3.45 | +0.00 |
| `vol_aug=True,  c_stft=0` | 3.31 | −0.14（噪声内） |
| **`vol_aug=True, c_stft=4`（当前）** | **3.53** | **+0.08** |

结论：**MR-STFT 与 vol_aug 合计只增加约 0.2 s/步（~2–5%），不是瓶颈。**
孤立热测得到的 3.53 s/步与旧运行 13 天平均的 6.54 s/步差异较大，
最可能来自旧运行期间的机器负载/持续训练下的降频（旧数据是连续 13 天的真实平均）。

| max_steps | 按 6.54 s/步（保守） | 按 3.53 s/步（乐观） |
|---|---|---|
| 200k | ~15 天 | ~8 天 |
| **300k（当前）** | **~23 天** | **~12 天** |
| 500k | ~38 天 | ~20 天 |

**规划请用保守列。** 若想改训练长度，只需改 `max_steps`，余弦周期会跟随。
（`lr_horizon_steps: 0` 表示跟随 `max_steps`；如需固定周期则显式填该键。）

### 9.1 检查点全量保留（用于后期分析）

`keep_ckpts: 0` 表示**永不删除**任何检查点。已补上两项配套能力：

- **每个检查点内部记录 `global_step`**（`utils.save_checkpoint(..., extra={'global_step': N})`）。
  历史上该字段存的是 `iteration`=epoch，与文件名里的步数不一致，后期按步对齐
  TensorBoard 曲线时容易错位。现已同时保留两者，且 `extra` 使用 `setdefault`，
  不会覆盖 `model` / `iteration` / `optimizer` / `learning_rate`。
- **磁盘监控**：每次保存后打印剩余空间；首次保存时用实测的单组体积
  （G+D，实测约 1473 MB）外推总占用。低于 20 GB 时在 stdout 和 stderr 各警告一次。

容量核算（实测：`G`=598.8 MB、`D`=874.2 MB，单组 **1473 MB**）：

| eval_interval | 300k 步的组数 | 占用 |
|---|---|---|
| 1000 | 300 | ~432 GB |
| **2000（当前）** | **150** | **~216 GB** |
| 5000 | 60 | ~86 GB |

当前 `C:` 剩余 383 GB，150 组 × 1.473 GB ≈ 216 GB，可行但余量不算宽裕。
若后续把 `max_steps` 调大到 500k，全量保留会变成约 360 GB 而触及上限。
此时三个可选杠杆：调大 `eval_interval`、把 `keep_ckpts` 设为有限值、
或对旧检查点执行 `tools/analyze_checkpoints.py` 里提到的"仅保留权重"瘦身。

> ⚠️ `preprocess_flist_config.py` 会用 `configs_template/config_template.json`
> 重写 `configs/config.json`。模板里 `keep_ckpts` 仍是 3（面向通用用户的保守默认），
> 若重新生成配置，记得把 `keep_ckpts` 改回 0。启动时 `[CKPT]` 一行会打印实际生效的策略。

---

## 10. 明确**没有**改的东西，以及原因

| 项 | 为什么不动 |
|---|---|
| 谱底 `1e-6` 加在 `sqrt` 内（`modules/mel_processing.py:67`） | 改动会改变所有已缓存的 `.spec.pt` / `.mel.npy` 数值，强制全量重跑 6003 个文件的预处理。实测其效果只是把 log 幅度下限固定在 −6.91，而 `mel.npy` 实测最小值 −11.45，`clip_val=1e-5`（−11.51）本就从不触发——无实际收益，不值得付重跑代价 |
| F0 插值改到对数域（各 `*F0Predictor.py`） | 需要重新生成全部 `.f0.npy` 才会生效。且实测数量级是二阶小量：相邻预测帧 10 ms 内 F0 变化仅几个百分点，线性与对数插值之差约 0.5 音分，可忽略 |
| NSF 源模块浊音帧噪声（`vdecoder/hifigan/models.py:278`） | 这是 NSF-HiFiGAN 的**标准**形式，同一份代码训练的预训练声码器工作正常；实测谐波源量级合理（0.049，`sine_amp=0.1`），该噪声仅 −24 dB。改它会偏离已验证的配方 |
| 帧对齐 / `lmin` 截断（`data_utils.py`） | 复核后确认是对的：`mel` 帧数、`spec` 长度与 `audio` 长度按 hop 精确一致（集成测试实测 `y_mel=y_hat_mel=(2,80,20)`、`y_s=y_hat=(2,1,10240)`） |
| 扩散模型高频过量（实测 +5.7～+6.9 dB） | 属于**扩散模型**的问题，而 `model_188000.pt` 本次保留不重训。修法（Min-SNR 重加权 / logit-normal 时间步采样）留到重训扩散模型时再做 |

---

## 11. 与原项目 `C:\Users\Qisato\Desktop\Code\so-vits-svc` 的交叉核对

用「去注释 + 规范化空白」的语义级 diff 比较了原项目与该 fork 在我改动**之前**的 HEAD
（`models.py` / `data_utils.py` / `modules/modules.py` / `modules/losses.py` / `modules/commons.py`）：

**结论：fork 相对原项目没有行为回归。** 差异只有：

| 差异 | 方向 |
|---|---|
| `CombinedDiscriminator`（MPD **+ MSD**） | fork 改进（MSD 是 HiFi-GAN 标准组件，原项目只有 MPD） |
| `data_utils.TextAudioCollate` 用 `zeros(dtype=...)` 而非 `FloatTensor` + `zero_()` | fork 改进（支持 bf16/fp16 训练） |
| `max_speclen` 参数化（原项目硬编码 `800` / `790`） | fork 改进（等价，但可配置） |
| `log10_vol_shift` 下界 −1 → −0.5 | fork 限制了音量增强幅度 |
| `clip_grad_value_` 语句顺序 | 无实质差异（且是死代码） |

**同时确认：我修的那些问题在原项目里全部存在**，即都是上游遗留、不是从原项目引入的：

| 问题 | 原项目 | 本次 |
|---|---|---|
| `init_weights` 不初始化 bias | `modules/commons.py:25-31` 同样只动 weight | 已修（§4） |
| `normalize_f0` 哨兵 9999 / 静默 `exit(0)` | `utils.py:31-45` 完全相同 | 已修（§5） |
| `load_checkpoint` 形状不匹配静默降级 | 同样的 `try/except` | 已修（§6） |
| flow 的 `FFT` 用因果掩码 | `attentions.py:40,51` 完全相同 | 已修（§8） |
| 谱底 `1e-6` 在 `sqrt` 内 | `mel_processing.py:63` 完全相同 | 有意保留（§10） |
| NSF 浊音帧噪声 | `hifigan/models.py:245,265` 完全相同 | 有意保留（§10） |
| LR 按 epoch 衰减 | `ExponentialLR(last_epoch=epoch_str-2)` + 每 epoch `step()` | 已替换为 step 级余弦（§2） |
| 只有 log-mel L1、无 STFT 损失 | 无 `c_stft`、无 STFT 损失 | 已新增（§1） |

**唯一需要你决策的差异**：原项目在 `vdecoder/hifigan/models.py:333` **硬编码 `harmonic_num=8`**
（与 `pretrain/nsf_hifigan` 的 `l_linear` `(1,9)` 一致），而本 fork 改为配置驱动、
`configs/config.json` 里是 **16**。主模型的 `dec` 是从零训练、不加载该预训练权重，
所以 8/16 都不影响权重兼容性，只影响激励源谐波个数。**本次未改动**，保持 fork 的 16。
若你想与原项目/预训练声码器完全对齐，把 `model.harmonic_num` 改成 8 即可（同时会改变
`dec.m_source.l_linear` 的形状，但因为是全新训练所以无影响）。

---

## 12. 最后一遍检查：新发现并修复的问题

这一轮把测试从"单元级"提升到"真实 `run()` 全链路"，因此在 CPU 测试里看不到的
问题暴露了出来。**如果不做这一步，训练会在第一个 epoch 直接崩。**

### 12.1 致命：`stft_criterion` 在 `device` 定义之前使用（会 NameError）

`train_and_evaluate` 里 `stft_criterion = MultiResolutionSTFTLoss(...).to(device)`
原本写在 `device = torch.device(f'xpu:{rank}')` **之前**，第一轮进入该函数就抛
`NameError: name 'device' is not defined`。已把 STFT 损失的构建移到 device 解析之后。

之所以之前没发现：先前的集成测试自己构建 criterion、没有调用 `train_and_evaluate`。
现在补了 `tmp/e2e_xpu_train_step.py`，在真机 XPU 上直接调用 `train_and_evaluate`，
并断言它不抛异常、LR 符合调度、TTUR 生效、检查点/标量都写对。

### 12.2 误导性诊断：XPU 显存告警每轮必触发

```
⚠️ WARNING: Only 493MB on XPU - model may not be training!
```

该检查用固定 500 MB 阈值，而模型刚 `.to(device)` 后分配器还没增长，实测参数本身
就是 491 MB —— 于是每轮训练都会打出一条假警告。现在阈值改为
`0.5 × 参数字节数`，实测输出 `493 MB (parameters alone = 491 MB)`，不再误报。

### 12.3 启动配置只进 stdout，不进 `train.log`

`[LR] schedule=...` 与 `[CKPT] keep_ckpts=...` 原本只 `print`。既然你后期要靠日志
做进度分析，现在**同时写入 `train.log`**，事后能确认本次运行实际用的调度与保留策略。

### 12.4 `[STFT]` 每个 epoch 重复打印

已限制为只在 `epoch == 1` 打印一次（并同步写入日志）。

### 12.5 交叉验证通过的既有逻辑

`run()` 全链路（真机 XPU、mini 数据集、`max_steps=3`）实测：

```
[LR] schedule=cosine step=0 lr_g=5.000e-08 lr_d=2.500e-08
[CKPT] keep_ckpts=0 -> **全量保留**，不删除任何检查点
[STFT] multi-resolution STFT loss enabled, c_stft=4.0, 4 resolutions=[...]
[LR] step 1: lr_g=1.000e-07 lr_d=5.000e-08
[LR] step 3: lr_g=2.000e-07 lr_d=1.000e-07
====> Reached max_steps=3. Saving final checkpoint G_3.pth / D_3.pth
```

warmup 线性上升、TTUR 恒为一半、`max_steps` 正确退出、检查点含 `global_step`。

---

## 13. 验证

```bash
# 快速（CPU）
python tmp/smoke_training_changes.py      # MR-STFT / init_weights / normalize_f0 / LR / 检查点校验
python tmp/integration_one_step.py        # SynthesizerTrn 前向 + 双向反向 + 手写训练步
python tmp/verify_config_paths.py         # 从真实配置构建 STFT 损失、LR 曲线、权重
python tmp/verify_data_pipeline.py        # collate 形状 / uv 二值 / vol_aug 生效
python tmp/verify_ckpt_retention.py       # global_step 写入、字段不可覆盖、磁盘外推
python tmp/preflight_check.py             # 数据体检（见下）
python tmp/calibrate_cstft.py             # c_stft 的真实语料标定
python tmp/semantic_diff_vs_original.py   # 与原项目的语义级 diff（§11）

# 真机 XPU（关键）
python tmp/e2e_xpu_train_step.py          # 直接调用 train_and_evaluate
python tmp/e2e_xpu_run.py                 # 直接调用 run()（全新启动→warmup→保存→max_steps 退出）
python tmp/attribute_step_time.py         # 步速归因
```

全部 exit=0。关键结果：

- **`preflight_check.py` 全绿**，其中两条最有价值：
  - 训练期的音频幅值（scipy `/32768`）与预处理期（librosa float）**逐样本完全相同**
    （max |diff| = 0.0）→ 启用 `vol_aug` 后在线重算的谱与缓存谱口径一致；
  - 缓存的 `.spec.pt` 与重新计算的结果**完全一致**（rel = 0.0）→ 缓存没有失效。
  - 另确认：5992 条训练样本的 wav/`.f0.npy`/`.spec.pt`/`.soft.pt`/`.vol.npy` 全部存在；
    说话人目录都在 `config.spk` 内；train/val **无重叠**；全部 16-bit / 44.1 kHz / 单声道；
    `huawu_excluded_lowqual`(19) 与 `huawu_excluded_sign`(94) **确实不在训练列表里**。
- **`integration_one_step.py`**：真实配置下形状 `y_mel=y_hat_mel=(2,80,20)`、
  `y_s=y_hat=(2,1,10240)` 精确一致。
- **`e2e_xpu_run.py`**：全新启动（目录无检查点）不抛假异常，正确走到 `max_steps` 并保存。

> 注：`e2e_xpu_run.py` 里把 `DataLoader` 的 `num_workers` 强制为 0，原因是当前沙箱
> 不允许创建命名管道（`run()` 的 eval loader 硬编码 `num_workers=1`）。
> 真实训练环境没有这个限制，上一轮 170k 步就是这么跑的。

---

## 14. 优雅停机（随时可停，且不污染 `logs/`）

**动机**：常规 checkpoint 只在 `global_step % eval_interval == 0` 时保存（当前 2000 步
≈ 3.4 h）。这个 run 已经被中断 3 次，每次都丢掉了最多 2000 步（累计约 5.4 h 白跑）。

**两种触发方式**（都在**当前优化步完整结束之后**才生效，保证存下的是确定状态）：

1. **信号**：前台 `Ctrl+C`，或 POSIX `kill -TERM <pid>`。
   第一次 → 保存后退出；**第二次 → 立刻中止且不保存**（用于"连存盘都想跳过"的情况）。
2. **STOP 文件**：在后台运行、或 Windows 上（`Stop-Process` 发不出可捕获信号）时用这个：

   ```powershell
   New-Item -ItemType File -Force resume_state\STOP
   ```

   程序每步检查一次该文件，发现后保存、退出，并**自动删除**该文件（避免下次启动立刻又停）。

**保存在哪里**：`<resume_dir>/G_<step>.pth`、`D_<step>.pth`，默认 `resume_state/`，
**刻意放在 `logs/` 之外**——它是续训用的临时状态，不计入最终结果：

- `logs/` 里的正式 checkpoint 节奏完全不变；
- 目录里只保留最新一对（每次覆盖，不会累积）；
- 一旦 `logs/` 出现了步数更高的正式 checkpoint，这份临时状态会被**自动删除**；
- 文件里带 `resume_only: True` 标记和 `global_step`；
- `resume_state/` 已加入 `.gitignore`。

**续训**：直接重新启动即可。`safe_load_latest_checkpoint` 现在会同时扫描 `logs/` 和
`resume_dir`，**取步数最高者**，所以会优先用上这份临时状态。为此也修了一个隐患：
原来按 `"".join(filter(str.isdigit, path))` 排序，会把目录名里的数字算进去
（`logs/44k/...` → `"44"+step`），一旦同时扫描多个目录就会排错；现在改为只解析
文件名里的 `_<step>.pth`。

**顺带修复**：`utils.save_checkpoint` 改为先写 `.tmp` 再 `os.replace`，保证不会出现
"被 kill 时留下一个截断的 checkpoint"。这个保护对本机所有 checkpoint 生效。

**代价**：`resume_state/` 常驻约 1.47 GB。

**验证**：`tmp/e2e_graceful_stop.py`（14 项断言，真机 XPU）覆盖了保存位置、`logs/`
不受污染、STOP 文件被消费、无 `.tmp` 残留、续训优先选用、以及被正式 checkpoint
超越后自动清理；另外单独验证了信号 handler 的"第一次优雅 / 第二次立即中止"行为。

> ⚠️ 这些改动**下次启动才生效**。正在运行的进程已经把旧代码载入内存，所以本次停机
> 仍然只能靠等 `eval_interval` 的保存点。

---

## 15. 回滚

```bash
git stash            # 或
git checkout -- train.py utils.py modules/commons.py modules/attentions.py configs/config.json configs_template/
rm modules/stft_loss.py
```

注意：`configs/config.json` 的改动包含你先前把 `max_steps` 改到 1M 的修改，
`git checkout` 会一并回退。
