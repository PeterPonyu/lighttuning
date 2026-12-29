"""The three networks: ResEnc-L (CNN), Primus-M (transformer) and the SFCN, a small CNN.

The first two are rebuilt from the names and shapes of the tensors in the released weight files, the transformer with the blocks of
timm. The files are https://huggingface.co/MIC-DKFZ/ResEncL-OpenMind-SimCLR and https://huggingface.co/MIC-DKFZ/PrimusM-OpenMind-MAE. Both return the features that the head reads: the mean over the last stage or block.
"""
from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn.functional as F
from timm.models.eva import EvaBlock
from torch import nn


def released(path) -> dict[str, torch.Tensor]:
    """The tensors of a released file. Only tensors and plain containers are loaded, so a file cannot run code."""
    return torch.load(path, map_location="cpu", weights_only=True)["network_weights"]


# ---- ResEnc-L
WIDTH = (32, 64, 128, 256, 320, 320)  # channels of the six stages
DEPTH = (1, 3, 4, 6, 6, 6)  # residual blocks in each stage


def convolution(before: int, after: int, kernel: int = 3, stride: int = 1, bias: bool = True) -> nn.Sequential:
    """Convolution, then instance normalisation."""
    conv = nn.Conv3d(before, after, kernel, stride=stride, padding=(kernel - 1) // 2, bias=bias)
    return nn.Sequential(OrderedDict(conv=conv, norm=nn.InstanceNorm3d(after, affine=True)))


class Block(nn.Module):
    """Two convolutions beside a shortcut. The shortcut pools where the block shrinks the grid, and widens where it adds channels."""

    def __init__(self, before: int, after: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1, self.conv2 = convolution(before, after, stride=stride), convolution(after, after)
        self.skip = nn.Sequential()
        if stride > 1:
            self.skip.append(nn.AvgPool3d(stride))
        if after > before:
            self.skip.append(convolution(before, after, kernel=1, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.leaky_relu(self.conv1(x))
        return F.leaky_relu(self.conv2(y) + self.skip(x))


class ResEncL(nn.Module):
    """Six stages. Each one after the first halves the grid."""

    dim = WIDTH[-1]

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(OrderedDict(convs=nn.Sequential(convolution(1, WIDTH[0]))))
        self.stages = nn.ModuleList()
        for before, after, depth in zip((None, *WIDTH), WIDTH, DEPTH):
            first = Block(before, after, stride=2) if before else Block(after, after)
            blocks = nn.Sequential(first, *[Block(after, after) for _ in range(depth - 1)])
            self.stages.append(nn.Sequential(OrderedDict(blocks=blocks)))

    def load(self, path) -> None:
        saved = released(path)
        self.load_state_dict({name: saved["encoder." + name] for name in self.state_dict()})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.leaky_relu(self.stem(x))
        for stage in self.stages:
            x = stage(x)
        return x.float().mean(dim=(2, 3, 4))


# ---- Primus-M
PATCH = 8
EVA = dict(mlp_ratio=8 / 3, swiglu_mlp=True, scale_mlp=True, qkv_fused=False, scale_attn_inner=True, num_prefix_tokens=0, init_values=0.1,
           norm_layer=nn.LayerNorm)  # PyTorch's, with an epsilon of 1e-5; that of timm has 1e-6


class PrimusM(nn.Module):
    """Tokens of 8 x 8 x 8 voxels in a cube of `size` voxels, 16 blocks with rotary position embedding."""

    dim, heads = 864, 12

    def __init__(self, size: int = 160, depth: int = 16) -> None:
        super().__init__()
        self.side = size // PATCH
        self.embed = nn.Conv3d(1, self.dim, PATCH, stride=PATCH)
        self.position = nn.Parameter(torch.zeros(1, self.side**3, self.dim))
        self.blocks = nn.ModuleList([EvaBlock(self.dim, self.heads, **EVA) for _ in range(depth)])
        self.register_buffer("turn", rotary(self.side, self.dim // self.heads), persistent=False)

    def load(self, path) -> None:
        saved, source, state = released(path), {"embed": "down_projection.proj", "position": "eva.pos_embed", "blocks": "eva.blocks"}, {}
        for name in self.state_dict():
            part, dot, rest = name.partition(".")
            state[name] = saved[source[part] + dot + rest]
        self.load_state_dict(state)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x).flatten(2).mT + self.position
        for block in self.blocks:
            tokens = block(tokens, rope=self.turn.to(tokens.dtype))
        return tokens.float().mean(dim=1)


def rotary(side: int, head_width: int) -> torch.Tensor:
    """Sine and cosine of the angles that turn queries and keys: one row per token, a third of the channels per axis."""
    bands = head_width // 6
    frequency = 1 / 10000 ** (torch.arange(bands) / bands)
    steps = torch.arange(side).float()
    angle = (torch.cartesian_prod(steps, steps, steps)[..., None] * frequency).flatten(1).repeat_interleave(2, dim=1)
    return torch.cat([angle.sin(), angle.cos()], dim=1)


# ---- SFCN
class SFCN(nn.Module):
    """The small CNN of Peng et al. (2021). It gives a probability to each of 40 ages; its prediction is their mean."""

    def __init__(self, channels: tuple[int, ...] = (32, 64, 128, 256, 256, 64), ages: tuple[float, float] = (4.0, 23.5), bins: int = 40) -> None:
        super().__init__()
        layers, before = [], 1
        for i, after in enumerate(channels):
            last = i == len(channels) - 1
            layers += [nn.Conv3d(before, after, 1 if last else 3, padding=0 if last else 1, bias=False), nn.BatchNorm3d(after)]
            layers += [nn.ReLU(inplace=True)] if last else [nn.MaxPool3d(2), nn.ReLU(inplace=True)]
            before = after
        self.body, self.drop, self.head = nn.Sequential(*layers), nn.Dropout(0.5), nn.Linear(before, bins)
        self.register_buffer("centres", torch.linspace(*ages, bins))

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.body(x).mean(dim=(2, 3, 4))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.scores(x).float().softmax(dim=-1) * self.centres).sum(dim=-1)

    def loss(self, x: torch.Tensor, ages: torch.Tensor) -> torch.Tensor:
        """Divergence from a normal distribution with an SD of 1 year around the true age."""
        wanted = torch.exp(-0.5 * (self.centres[None] - ages.float()[:, None]) ** 2)
        wanted = wanted / wanted.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return F.kl_div(self.scores(x).float().log_softmax(dim=-1), wanted, reduction="batchmean")
