"""K-FAC Kronecker factors for nn.Linear and nn.Conv2d, computed from forward/backward hooks, in the conventions of
Grosse & Martens (2016) as implemented by ASDL: for a layer with per-example inputs a_{i,t} (t = spatial locations, T of
them; T = 1 for Linear) and per-example output gradients g_{i,t} of the UNREDUCED per-example loss,
    A = (1/n) sum_i (1/T) sum_t [a_{i,t}; 1] [a_{i,t}; 1]^T      ((in*k*k + 1) x (in*k*k + 1), bias folded in)
    B = (1/n) sum_i sum_t g_{i,t} g_{i,t}^T                        (out x out)
so that A kron B approximates (1/n) sum_i vec(grad_i) vec(grad_i)^T, the per-example-mean empirical Fisher block of the
layer's (weight, bias). The "mc" variant draws labels from the model's predictive distribution (true-Fisher estimate).
No reliance on laplace-torch or ASDL; `asdl_kron_factors` is provided only to cross-check against ASDL (which keeps the
bias out of A; our A folds it in as the last row/column, so the weight blocks are compared)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _unfold(module: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """n x C x H x W -> n x (C k k) x T, in the same (C, kh, kw) order as module.weight.reshape(out, -1)."""
    return F.unfold(x, module.kernel_size, dilation=module.dilation, padding=module.padding, stride=module.stride)


class KFAC:
    """Accumulates A and B for every Linear/Conv2d of a model over calls to `accumulate(x, y)`."""

    def __init__(self, model: nn.Module, loss: str = "ce"):
        self.model = model
        self.layers = {n: m for n, m in model.named_modules() if isinstance(m, (nn.Linear, nn.Conv2d))}
        self.A = {n: None for n in self.layers}
        self.B = {n: None for n in self.layers}
        self.n = 0
        self._in = {}
        self._handles = []
        for name, m in self.layers.items():
            self._handles.append(m.register_forward_hook(self._fwd(name)))
            self._handles.append(m.register_full_backward_hook(self._bwd(name)))

    def _fwd(self, name):
        def hook(module, inp, out):
            self._in[name] = inp[0].detach()
        return hook

    def _bwd(self, name):
        def hook(module, grad_in, grad_out):
            g = grad_out[0].detach()  # gradient of the SUM of per-example losses w.r.t. the layer output
            x = self._in[name]
            if isinstance(module, nn.Conv2d):
                a = _unfold(x, module) if False else _unfold(module, x)  # n x (C k k) x T
                T = a.shape[-1]
                ones = a.new_ones(a.shape[0], 1, T)
                a = torch.cat([a, ones], 1) if module.bias is not None else a
                A = torch.einsum("nit,njt->ij", a, a) / T
                g = g.flatten(2)  # n x out x T
                B = torch.einsum("nit,njt->ij", g, g)
            else:
                a = x.reshape(-1, x.shape[-1])
                a = torch.cat([a, a.new_ones(a.shape[0], 1)], 1) if module.bias is not None else a
                g = g.reshape(-1, g.shape[-1])
                A = a.T @ a
                B = g.T @ g
            self.A[name] = A.double() if self.A[name] is None else self.A[name] + A.double()
            self.B[name] = B.double() if self.B[name] is None else self.B[name] + B.double()
        return hook

    def accumulate(self, x: torch.Tensor, y: torch.Tensor, sampled: bool = False) -> None:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if sampled:
            with torch.no_grad():
                y = torch.distributions.Categorical(logits=logits.detach()).sample()
        F.cross_entropy(logits, y, reduction="sum").backward()  # per-example (unreduced) losses summed -> g_i unscaled
        self.n += x.shape[0]

    def factors(self) -> dict:
        """Per-layer (A, B) as per-example means."""
        return {n: (self.A[n] / self.n, self.B[n] / self.n) for n in self.layers if self.A[n] is not None}

    def remove(self) -> None:
        for h in self._handles:
            h.remove()


def kfac_factors(model: nn.Module, X: torch.Tensor, Y: torch.Tensor, n: int, chunk: int, gen, dev, sampled: bool = False) -> dict:
    """K-FAC factors from n examples of (X, Y) drawn with `gen`, in chunks."""
    k = KFAC(model)
    idx = torch.randint(0, X.size(0), (n,), generator=gen).to(dev)
    for i in range(0, n, chunk):
        k.accumulate(X[idx[i : i + chunk]], Y[idx[i : i + chunk]], sampled=sampled)
    out = k.factors()
    k.remove()
    model.zero_grad(set_to_none=True)
    return out


def param_names_of_layer(model: nn.Module) -> dict:
    """layer name -> (weight param name, bias param name or None)."""
    out = {}
    for n, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            out[n] = (f"{n}.weight", f"{n}.bias" if m.bias is not None else None)
    return out


def asdl_kron_factors(model: nn.Module, x: torch.Tensor, y: torch.Tensor, sampled: bool = False) -> dict:
    """Cross-check: ASDL's SHAPE_KRON factors (per-example means) for the same batch."""
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    if (repo / "asdl_master").exists():
        sys.path.insert(0, str(repo))
    from asdl_master.asdl import FISHER_EMP, FISHER_MC, SHAPE_KRON, FisherConfig, get_fisher_maker

    cfg = FisherConfig(fisher_type=FISHER_MC if sampled else FISHER_EMP, fisher_shapes=[SHAPE_KRON], loss_type="cross_entropy", data_size=len(x))
    fm = get_fisher_maker(model, cfg)
    out = fm.setup_model_call(model, x)
    fm.setup_loss_call(nn.CrossEntropyLoss(), out, y)
    fm.forward_and_backward()
    res = {}
    for n, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)) and getattr(m, "fisher", None) is not None and m.fisher.has_kron:
            res[n] = (m.fisher.kron.A.detach().double(), m.fisher.kron.B.detach().double())
    model.zero_grad(set_to_none=True)
    return res
