import time

import librosa
import numpy as np
import torch
from torch.amp import GradScaler, autocast

from diffusion.logger import utils
from diffusion.logger.saver import Saver


def test(args, model, vocoder, loader_test, saver, eval_model=None):
    """``eval_model`` lets validation run on the EMA weights without disturbing
    the live parameters; the EMA copy is what gets saved and shipped."""
    print(' [*] testing...')
    model.eval()
    ev = eval_model if eval_model is not None else model
    ev.eval()

    # losses
    test_loss = 0.
    loss_count = 0
    
    # intialization
    num_batches = len(loader_test)
    rtf_all = []
    
    # run
    with torch.no_grad():
        for bidx, data in enumerate(loader_test):
            fn = data['name'][0].split("/")[-1]
            speaker = data['name'][0].split("/")[-2]
            print('--------')
            print('{}/{} - {}'.format(bidx, num_batches, fn))

            # unpack data
            for k in data.keys():
                if not k.startswith('name'):
                    data[k] = data[k].to(args.device)
            print('>>', data['name'][0])

            # forward
            st_time = time.time()
            mel = ev(
                    data['units'], 
                    data['f0'], 
                    data['volume'], 
                    data['spk_id'],
                    gt_spec=None if model.k_step_max == model.timesteps else data['mel'],
                    infer=True, 
                    infer_speedup=args.infer.speedup, 
                    method=args.infer.method,
                    k_step=model.k_step_max
                    )
            signal = vocoder.infer(mel, data['f0'])
            ed_time = time.time()
                        
            # RTF
            run_time = ed_time - st_time
            song_time = signal.shape[-1] / args.data.sampling_rate
            rtf = run_time / song_time
            print('RTF: {}  | {} / {}'.format(rtf, run_time, song_time))
            rtf_all.append(rtf)
           
            # loss
            # One forward per validation item is enough: the loader already
            # averages over the whole validation set, whereas repeating the same
            # batch args.train.batch_size times cost 32x the compute for a
            # marginal variance reduction.
            loss = ev(
                data['units'], 
                data['f0'], 
                data['volume'], 
                data['spk_id'], 
                gt_spec=data['mel'],
                infer=False,
                k_step=model.k_step_max)
            test_loss += loss.item()
            loss_count += 1
            
            # log mel
            saver.log_spec(f"{speaker}_{fn}.wav", data['mel'], mel)
            
            # log audi
            path_audio = data['name_ext'][0]
            audio, sr = librosa.load(path_audio, sr=args.data.sampling_rate)
            if len(audio.shape) > 1:
                audio = librosa.to_mono(audio)
            audio = torch.from_numpy(audio).unsqueeze(0).to(signal)
            saver.log_audio({f"{speaker}_{fn}_gt.wav": audio,f"{speaker}_{fn}_pred.wav": signal})
    # report
    test_loss /= max(loss_count, 1)
    
    # check
    print(' [test_loss] test_loss:', test_loss)
    print(' Real Time Factor', np.mean(rtf_all))
    return test_loss


def cosine_lr(step, total_steps, warmup_steps, peak_lr, min_ratio):
    """Stateless LR: a pure function of the global step, so resuming from any
    checkpoint reproduces exactly the same schedule (no scheduler state to
    restore, no drift after a restart)."""
    import math
    s = max(1, int(step))
    total_steps = max(int(total_steps), warmup_steps + 1)
    if s <= warmup_steps:
        return peak_lr * s / warmup_steps
    p = (s - warmup_steps) / (total_steps - warmup_steps)
    p = min(max(p, 0.0), 1.0)
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p)))


def train(args, initial_global_step, model, optimizer, ema, vocoder, loader_train, loader_test):
    # saver
    saver = Saver(args, initial_global_step=initial_global_step)

    # model size
    params_count = utils.get_network_paras_amount({'model': model})
    saver.log_info('--- model size ---')
    saver.log_info(params_count)

    # LR schedule configuration (stateless; see cosine_lr)
    total_steps = int(getattr(args.train, 'total_steps', 200000) or 200000)
    warmup_steps = int(getattr(args.train, 'warmup_steps', 2000) or 0)
    min_ratio = float(getattr(args.train, 'lr_min_ratio', 0.05) or 0.05)
    peak_lr = float(args.train.lr)
    saver.log_info(
        f'--- lr schedule: cosine, peak {peak_lr:g}, warmup {warmup_steps}, '
        f'total_steps {total_steps}, min_ratio {min_ratio:g} ---')
    saver.log_info(f'--- EMA: decay {ema.decay}, warmup {ema.warmup_steps} ---')
    
    # run
    num_batches = len(loader_train)
    model.train()
    saver.log_info('======= start training =======')
    # 根据设备类型初始化GradScaler
    if args.device == 'xpu':
        scaler = GradScaler(args.device, enabled=getattr(args.train, 'amp_enabled', True))
    else:
        # CPU或其他设备不使用GradScaler
        scaler = GradScaler('cpu', enabled=False)
    
    if args.train.amp_dtype == 'fp32':
        dtype = torch.float32
    elif args.train.amp_dtype == 'fp16':
        dtype = torch.float16
    elif args.train.amp_dtype == 'bf16':
        dtype = torch.bfloat16
    else:
        raise ValueError(' [x] Unknown amp_dtype: ' + args.train.amp_dtype)
    saver.log_info("epoch|batch_idx/num_batches|output_dir|batch/s|lr|time|step")
    stop = False
    for epoch in range(args.train.epochs):
        for batch_idx, data in enumerate(loader_train):
            saver.global_step_increment()
            optimizer.zero_grad()

            # stateless cosine+warmup LR, a pure function of the global step
            cur_lr = cosine_lr(saver.global_step, total_steps, warmup_steps,
                               peak_lr, min_ratio)
            for group in optimizer.param_groups:
                group['lr'] = cur_lr

            # unpack data
            for k in data.keys():
                if not k.startswith('name'):
                    data[k] = data[k].to(args.device)
            
            # forward
            if dtype == torch.float32:
                loss = model(data['units'].float(), data['f0'], data['volume'], data['spk_id'], 
                                aug_shift = data['aug_shift'], gt_spec=data['mel'].float(), infer=False, k_step=model.k_step_max)
            else:
                with autocast(device_type=args.device, dtype=dtype):
                    loss = model(data['units'], data['f0'], data['volume'], data['spk_id'], 
                                    aug_shift = data['aug_shift'], gt_spec=data['mel'], infer=False, k_step=model.k_step_max)
            
            # handle nan loss
            if torch.isnan(loss):
                raise ValueError(' [x] nan loss ')
            else:
                # backpropagate
                if dtype == torch.float32:
                    loss.backward()
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                # keep the average in sync with the weights that just moved
                ema.update(model)
                
            # log loss
            if saver.global_step % args.train.interval_log == 0:
                current_lr =  optimizer.param_groups[0]['lr']
                saver.log_info(
                    'epoch: {} | {:3d}/{:3d} | {} | batch/s: {:.2f} | lr: {:.6} | loss: {:.3f} | time: {} | step: {}'.format(
                        epoch,
                        batch_idx,
                        num_batches,
                        args.env.expdir,
                        args.train.interval_log/saver.get_interval_time(),
                        current_lr,
                        loss.item(),
                        saver.get_total_time(),
                        saver.global_step
                    )
                )
                
                saver.log_value({
                    'train/loss': loss.item()
                })
                
                saver.log_value({
                    'train/lr': current_lr
                })
            
            # validation
            if saver.global_step % args.train.interval_val == 0:
                optimizer_save = optimizer if args.train.save_opt else None

                # save latest: the EMA weights go into 'model' (so inference and
                # load_model_vocoder pick them up unchanged), the live weights
                # into 'model_raw' so training can resume exactly.
                saver.save_model(ema.forward(), optimizer_save,
                                 postfix=f'{saver.global_step}',
                                 extra={'model_raw': model.state_dict(),
                                        'ema_updates': ema.num_updates})
                last_val_step = saver.global_step - args.train.interval_val
                if last_val_step % args.train.interval_force_save != 0:
                    saver.delete_model(postfix=f'{last_val_step}')
                
                # run testing set on the EMA weights
                test_loss = test(args, model, vocoder, loader_test, saver,
                                 eval_model=ema.forward())
                
                # log loss
                saver.log_info(
                    ' --- <validation> --- \nloss: {:.3f}. '.format(
                        test_loss,
                    )
                )
                
                saver.log_value({
                    'validation/loss': test_loss
                })
                
                model.train()

            # total_steps is the horizon the LR schedule is built for, so it also
            # has to be the stopping condition; otherwise the run continues past
            # the point where the cosine has already bottomed out.
            if saver.global_step >= total_steps:
                saver.log_info(
                    f' --- reached total_steps={total_steps}, stopping ---')
                stop = True
                break
        if stop:
            break

    # final save so the last (possibly unfinished) interval is not lost
    optimizer_save = optimizer if args.train.save_opt else None
    saver.save_model(ema.forward(), optimizer_save,
                     postfix=f'{saver.global_step}',
                     extra={'model_raw': model.state_dict(),
                            'ema_updates': ema.num_updates})
    saver.log_info(
        f' --- training finished at step {saver.global_step} (EMA weights saved) ---')

                          
