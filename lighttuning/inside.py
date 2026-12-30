"""What tuning changes inside a network: the size of the change of every tuned part, relative to the part before."""
from __future__ import annotations

from collections import defaultdict

import torch
from torch import nn


def part(name: str) -> tuple[str, str]:
    """Where a value lies ("stem", "stage 1" to "stage 6", "block 1" to "block 16") and, in the CNN, its kind: "weights", "scales" or "biases"."""
    first, *rest = name.split(".")
    if first == "blocks":
        return f"block {int(rest[0]) + 1}", ""
    if first not in ("stem", "stages"):
        return first, ""
    kind = "biases" if name.endswith("bias") else "scales" if name.endswith("norm.weight") else "weights"
    return "stem" if first == "stem" else f"stage {int(rest[0]) + 1}", kind


@torch.no_grad()
def change(start: nn.Module, tuned: nn.Module) -> dict[tuple[str, str], float]:
    """Norm of the change of every tuned part, divided by the norm of the part in the network `start` from which tuning began.

    Both are encoders (`Tuned.encoder`). A low-rank update is compared with the weights of the linear layer to which it is added.
    """
    before, moved, size = dict(start.named_parameters()), defaultdict(float), defaultdict(float)
    for name, value in tuned.named_parameters():
        if not value.requires_grad or name.endswith(".up"):
            continue
        if name.endswith(".down"):
            layer = tuned.get_submodule(name.removesuffix(".down"))
            old, step = layer.base.weight, 2.0 * layer.up @ layer.down
        else:
            old = before[name].to(value)
            step = value - old
        moved[part(name)] += float(step.double().square().sum())
        size[part(name)] += float(old.double().square().sum())
    return {k: (moved[k] / size[k]) ** 0.5 if size[k] else float("inf") for k in moved}


@torch.no_grad()
def scales(encoder: nn.Module, stage: str = "stem") -> torch.Tensor:
    """All normalisation scales of one stage of the CNN, one per channel."""
    return torch.cat([p.detach().cpu() for name, p in encoder.named_parameters() if part(name) == (stage, "scales")])
