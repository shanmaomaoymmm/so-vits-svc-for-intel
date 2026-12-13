"""Exponential moving average of model weights for the diffusion model.

Diffusion sampling is sensitive to weight noise; an EMA copy of the weights is
the standard mitigation and costs one multiply-add per parameter per step.

The decay ramps up over the first steps (the usual ``(1+n)/(10+n)`` warmup) so
the average is not dominated by the random initialisation.

Checkpoint compatibility: the training loop writes the EMA weights into the
``model`` key (so ``load_model_vocoder`` picks them up with no change) and the
raw weights into ``model_raw`` (so training can resume exactly).
"""
import copy

import torch


class EMA:
    def __init__(self, model, decay=0.9999, warmup_steps=2000):
        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self.num_updates = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _decay_for(decay, warmup_steps, n):
        """Standard ramp: avoids biasing the average toward the init weights."""
        if warmup_steps <= 0:
            return decay
        return min(decay, (1.0 + n) / (warmup_steps / 10.0 + n))

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        d = self._decay_for(self.decay, self.warmup_steps, self.num_updates)
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(d).add_(p.detach(), alpha=1.0 - d)
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)

    @torch.no_grad()
    def copy_from(self, model):
        """Initialise the average from a model (used when resuming)."""
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.copy_(p.detach())
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)
        self.num_updates = 0

    def load_state_dict(self, state_dict):
        """Restore the average from a checkpoint's ``model`` key."""
        self.shadow.load_state_dict(state_dict, strict=False)
        self.num_updates = 0

    def state_dict(self):
        return self.shadow.state_dict()

    def forward(self):
        return self.shadow
