"""Multi-resolution STFT loss.

Implements the objective from

    Yamamoto, Song & Kim, "Parallel WaveGAN: A fast waveform generation model
    based on generative adversarial networks with multi-resolution spectrogram"
    (ICASSP 2020), section 2.2,

also used by HiFi-GAN-style training recipes as a differentiable complement to
the (log-mel) L1 objective.

Rationale in this project
-------------------------
The generator was previously trained only with

    L1( log-mel(y), log-mel(y_hat) ) * 45

on an 80-bin, hop-512 log-mel.  Measured on the previous run this objective
saturated: the raw (unweighted) mel L1 reached ~0.447 after 20k steps and only
improved 8.6% over the following 150k steps, while the audio still carried
audible artifacts.  A log-magnitude mel spectrogram with ~8.6 ms hop is nearly
blind to phase and to fine spectral detail, so the objective simply stops
providing a useful gradient before the waveform is right.

The MR-STFT loss supplies gradients that are:

  * multi-resolution -- four analysis windows from 2048 down to 256 samples,
    so both long-term harmonic structure and short-term transients are
    constrained;
  * linear-magnitude aware -- the spectral-convergence term is a relative
    error |||S| - |S_hat|||_F / |||S|||_F, which does not saturate the way a
    log-domain L1 does in low-energy bins;
  * log-magnitude aware -- the second term is L1 in the log-magnitude domain,
    which weights quiet bins more, recovering the perceptual sensitivity the
    plain L1 loses.

Both terms are computed from the complex STFT of the same waveform that the
adversarial and mel objectives see, so the three losses stay consistent.

Notes
-----
* ``center=False`` is used so that the number of frames matches this project's
  spectrogram convention (``modules.mel_processing.spectrogram_torch`` also
  runs with ``center=False`` after an explicit ``(n_fft - hop) / 2`` pad).
* Computation is forced to float32.  bf16/fp16 STFT of a 2048-point window was
  already shown in this project to degrade into high-frequency noise.
* The module is registered with ``persistent=False`` buffers so it does not
  appear in ``state_dict`` and cannot break checkpoint compatibility.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Analysis configurations tuned for 44.1 kHz and a 10240-sample training segment.
# Every (n_fft, hop, win) triple satisfies win <= n_fft and n_fft <= segment.
DEFAULT_RESOLUTIONS = (
    (2048, 512, 2048),
    (1024, 256, 1024),
    (512, 128, 512),
    (256, 64, 256),
)


class _SingleSTFTLoss(nn.Module):
    """Spectral convergence + log-magnitude L1 at one resolution."""

    def __init__(self, n_fft, hop_length, win_length, eps=1e-7):
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length)
        self.eps = float(eps)
        self.register_buffer(
            "window", torch.hann_window(self.win_length), persistent=False
        )

    def _magnitude(self, x):
        """x: [B, T] float -> magnitude spectrogram [B, F, frames] (float32)."""
        x = x.float()
        if x.size(-1) < self.n_fft:
            x = F.pad(x, (0, self.n_fft - x.size(-1)))
        window = self.window.to(dtype=x.dtype, device=x.device)
        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=False,
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        return spec.abs()

    def forward(self, y, y_hat):
        """y, y_hat: [B, 1, T] or [B, T].  Returns (loss, sc, log_mag)."""
        y = y.reshape(y.size(0), -1)
        y_hat = y_hat.reshape(y_hat.size(0), -1)

        mag_r = self._magnitude(y)
        mag_g = self._magnitude(y_hat)

        # --- spectral convergence -------------------------------------
        # || |S| - |S_hat| ||_F / || |S| ||_F
        diff = torch.linalg.matrix_norm(mag_r - mag_g, ord="fro")
        denom = torch.linalg.matrix_norm(mag_r, ord="fro").clamp_min(self.eps)
        sc = torch.mean(diff / denom)

        # --- log-magnitude L1 -----------------------------------------
        log_r = torch.log(mag_r.clamp_min(self.eps))
        log_g = torch.log(mag_g.clamp_min(self.eps))
        log_mag = F.l1_loss(log_r, log_g)

        return sc + log_mag, sc.detach(), log_mag.detach()


class MultiResolutionSTFTLoss(nn.Module):
    """Sum of :class:`_SingleSTFTLoss` over several STFT resolutions.

    ``forward`` returns ``(loss, per_resolution)`` where ``per_resolution`` is a
    list of ``(sc, log_mag)`` tuples (detached) for logging.
    """

    def __init__(self, resolutions=None, eps=1e-7):
        super().__init__()
        resolutions = tuple(resolutions or DEFAULT_RESOLUTIONS)
        self.resolutions = resolutions
        self.losses = nn.ModuleList(
            [_SingleSTFTLoss(n_fft, hop, win, eps) for n_fft, hop, win in resolutions]
        )

    def forward(self, y, y_hat):
        if y.shape != y_hat.shape:
            raise ValueError(
                f"MR-STFT expects matching shapes, got {tuple(y.shape)} "
                f"and {tuple(y_hat.shape)}"
            )
        total = None
        per_res = []
        for fn in self.losses:
            loss, sc, log_mag = fn(y, y_hat)
            total = loss if total is None else total + loss
            per_res.append((float(sc), float(log_mag)))
        total = total / len(self.losses)
        return total, per_res
