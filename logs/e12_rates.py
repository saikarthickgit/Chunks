"""Pilot: rounds, n = 4, message into <mask> only, normalised sender, two message learning rates."""
import torch
from bidir import lang as L
for h in (1e-3, 3e-3):
    print("== message lr", h, flush=True)
    L.one("rounds", 4, 900, 2500, head_lr=h, out=L.OUT.parent / f"lang_pilot_norm_{h}"); torch.cuda.empty_cache()
