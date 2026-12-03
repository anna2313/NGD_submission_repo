"""CIFAR-10 convnets without batch statistics: plain (no norm), LayerNorm (GroupNorm(1, C) = LN over C,H,W per example),
and Fixup-style (per-layer scalar bias before and scale after each conv, depth-scaled init, no norm)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNetLN(nn.Module):
    def __init__(self, width: int = 64, n_classes: int = 10):
        super().__init__()
        w = width
        chans = [(3, w), (w, w), (w, 2 * w), (2 * w, 2 * w), (2 * w, 4 * w), (4 * w, 4 * w)]
        self.convs = nn.ModuleList([nn.Conv2d(i, o, 3, padding=1) for i, o in chans])
        self.norms = nn.ModuleList([nn.GroupNorm(1, o) for _, o in chans])
        self.fc = nn.Linear(4 * w, n_classes)

    def forward(self, x):
        for j, (c, nrm) in enumerate(zip(self.convs, self.norms)):
            x = F.relu(nrm(c(x)))
            if j in (1, 3):
                x = F.max_pool2d(x, 2)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


class ConvNetFixup(nn.Module):
    """Fixup-style: conv (bias-free) + learnable scalar scale + learnable scalar bias per layer; weights scaled by L^{-1/2}."""

    def __init__(self, width: int = 64, n_classes: int = 10):
        super().__init__()
        w = width
        chans = [(3, w), (w, w), (w, 2 * w), (2 * w, 2 * w), (2 * w, 4 * w), (4 * w, 4 * w)]
        self.convs = nn.ModuleList([nn.Conv2d(i, o, 3, padding=1, bias=False) for i, o in chans])
        L = len(chans)
        for c in self.convs:
            nn.init.kaiming_normal_(c.weight, nonlinearity="relu")
            c.weight.data.mul_(L ** -0.5)
        self.scales = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in chans])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in chans])
        self.fc = nn.Linear(4 * w, n_classes)
        nn.init.zeros_(self.fc.weight)

    def forward(self, x):
        for j, c in enumerate(self.convs):
            x = F.relu(c(x) * self.scales[j] + self.biases[j])
            if j in (1, 3):
                x = F.max_pool2d(x, 2)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def build_convnet(kind: str, width: int = 64) -> nn.Module:
    if kind == "plain":
        from cifar_shampoo_probe import ConvNet

        return ConvNet(width)
    if kind == "ln":
        return ConvNetLN(width)
    if kind == "fixup":
        return ConvNetFixup(width)
    raise ValueError(kind)


def group_of_param(name: str) -> str:
    """Per-layer groups: convs.j / fc for weights; 'bias' for all biases, 'scale' for Fixup scales, 'norm' for LN affine."""
    if name.startswith("scales"):
        return "scale"
    if name.startswith("biases") or name.endswith("bias"):
        return "bias"
    if name.startswith("norms"):
        return "norm"
    if name.startswith("convs."):
        return "c" + str(int(name.split(".")[1]) + 1)
    return name.split(".")[0]
