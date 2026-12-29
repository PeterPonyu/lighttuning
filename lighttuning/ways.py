"""The ways of tuning: which values of a pretrained network are trained. Every way also trains the head."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .networks import PrimusM, ResEncL

NORMS = (nn.InstanceNorm3d, nn.BatchNorm3d, nn.GroupNorm, nn.LayerNorm)
EARLY, LATE = ("stem.", "stages.0.", "stages.1.", "stages.2."), ("stages.3.", "stages.4.", "stages.5.")
LAST_BLOCKS = 8  # of the transformer's 16 that receive low-rank updates

# learning rates of the pretrained part that the search tries
FEW, LAST_STAGE, ALL = (3e-5, 1e-4, 3e-4, 9e-4), (1e-5, 3e-5, 9e-5, 3e-4), (3e-6, 9e-6, 3e-5, 9e-5)

# name: (network, rates to search, or the way whose rates it takes)
WAYS = {
    "cnn_frozen": (ResEncL, None),
    "cnn_late_biases": (ResEncL, FEW),
    "cnn_late_scales": (ResEncL, "cnn_late_biases"),
    "cnn_early": (ResEncL, "cnn_norm_and_bias"),
    "cnn_late": (ResEncL, "cnn_norm_and_bias"),
    "cnn_norm_and_bias": (ResEncL, FEW),
    "cnn_plus_last_stage": (ResEncL, LAST_STAGE),
    "cnn_full": (ResEncL, ALL),
    "transformer_frozen": (PrimusM, None),
    "transformer_norm_and_bias": (PrimusM, FEW),
    "transformer_lora_rank1": (PrimusM, "transformer_lora_rank8"),
    "transformer_lora_rank8": (PrimusM, FEW),
    "transformer_full": (PrimusM, ALL),
}


class LowRank(nn.Module):
    """A linear layer plus a trained update of rank `rank`, twice as strong as the product of its two factors. It starts at zero."""

    def __init__(self, base: nn.Linear, rank: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.base, self.drop = base.requires_grad_(False), nn.Dropout(dropout)
        self.down = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        plain = self.base(x)
        return plain + (2.0 * F.linear(F.linear(self.drop(x), self.down), self.up)).to(plain.dtype)


def add_low_rank(network: PrimusM, rank: int) -> None:
    """Low-rank updates of the four projections (query, key, value, output) in the attention of the last blocks."""
    for block in network.blocks[-LAST_BLOCKS:]:
        for name in ("q_proj", "k_proj", "v_proj", "proj"):
            setattr(block.attn, name, LowRank(getattr(block.attn, name), rank))


def scales_and_biases(network: nn.Module) -> dict[str, nn.Parameter]:
    """The scales and biases of all normalisation layers, and the biases of all convolutions (CNN) or linear layers (transformer)."""
    layer, found = nn.Conv3d if isinstance(network, ResEncL) else nn.Linear, {}
    for name, module in network.named_modules():
        if isinstance(module, NORMS):
            found |= {f"{name}.{k}": p for k, p in module.named_parameters(recurse=False)}
        elif isinstance(module, layer) and module.bias is not None:
            found[f"{name}.bias"] = module.bias
    return found


def choose(network: nn.Module, way: str) -> nn.Module:
    """Mark the values of `network` that this way trains."""
    kind = way.partition("_")[2]
    network.requires_grad_(kind == "full")
    if kind.startswith("lora"):
        add_low_rank(network, int(kind[-1]))
    elif kind not in ("full", "frozen"):
        chosen = scales_and_biases(network)
        if kind.startswith(("early", "late")):
            chosen = {k: p for k, p in chosen.items() if k.startswith(EARLY if kind == "early" else LATE)}
        if kind == "late_scales":
            chosen = {k: p for k, p in chosen.items() if k.endswith(".weight")}
        if kind == "late_biases":
            chosen = {k: p for k, p in chosen.items() if k.endswith(".bias")}
        for p in chosen.values():
            p.requires_grad_(True)
        if kind == "plus_last_stage":
            network.stages[-1].requires_grad_(True)
    return network


class Head(nn.Sequential):
    """Layer normalisation and a linear layer, always in single precision: the terms of a linear readout of frozen features are large and cancel."""

    def __init__(self, dim: int) -> None:
        super().__init__(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return super().forward(x.float())


class Tuned(nn.Module):
    """A pretrained network with a head for one number, prepared for one way of tuning. Without `weights` the network starts at random."""

    def __init__(self, way: str, weights=None, **network) -> None:
        super().__init__()
        self.way, self.encoder = way, WAYS[way][0](**network)
        if weights:
            self.encoder.load(weights)
        self.head = Head(self.encoder.dim)
        choose(self.encoder, way)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)).squeeze(-1)

    def trained(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
