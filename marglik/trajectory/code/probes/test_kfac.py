"""Checks for kfac.py (CPU): (1) single example on Linear: A kron B == exact outer product of the per-example gradient;
(2) batch: K-FAC trace and diagonal vs the exact per-example-mean empirical Fisher (approximation quality, reported);
(3) agreement with ASDL's SHAPE_KRON factors on Linear and Conv2d."""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kfac import KFAC, asdl_kron_factors, param_names_of_layer  # noqa: E402

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 4, 3, padding=1)
        self.c2 = nn.Conv2d(4, 5, 3, padding=1)
        self.fc1 = nn.Linear(5, 7)
        self.fc2 = nn.Linear(7, 10)

    def forward(self, x):
        x = F.relu(self.c2(F.relu(self.c1(x))))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


def per_example_grads(model, x, y):
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss(p, x1, y1):
        return F.cross_entropy(functional_call(model, p, (x1.unsqueeze(0),)), y1.unsqueeze(0))

    return vmap(grad(loss), in_dims=(None, 0, 0))(params, x, y)


def block_vec(g, wname, bname):
    """vec of the (weight, bias) gradient in K-FAC's (bias folded as the last input) layout: out x (in+1), row-major."""
    W = g[wname].reshape(g[wname].shape[0], g[wname].shape[1], -1)  # n x out x in
    if bname is not None:
        W = torch.cat([W, g[bname].unsqueeze(-1)], -1)  # n x out x (in+1)
    return W


def main():
    import copy
    model = Tiny()
    model_asdl = copy.deepcopy(model)  # ASDL registers plain backward hooks; torch forbids mixing them with full hooks on one module
    x = torch.randn(64, 3, 8, 8)  # batch larger than every layer dimension so ASDL does not take its 'swift' path
    y = torch.randint(0, 10, (64,))
    names = param_names_of_layer(model)
    # (1) single example exactness on Linear and Conv
    k = KFAC(model)
    k.accumulate(x[:1], y[:1])
    fac = k.factors(); k.remove()
    g1 = per_example_grads(model, x[:1], y[:1])
    for layer in ("fc1", "fc2", "c1", "c2"):
        A, B = fac[layer]
        G = block_vec(g1, *names[layer])[0]  # out x (in+1)
        exact = torch.outer(G.reshape(-1), G.reshape(-1))  # kron layout: vec row-major (out, in) -> B kron A
        kron = torch.kron(B, A)
        err = (kron - exact).norm() / exact.norm()
        note = "  OK" if err < 1e-8 else ("  (expected: conv K-FAC sums over locations independently)" if layer.startswith("c") else "  MISMATCH")
        print(f"(1) {layer}: single-example |B kron A - exact|/|exact| = {err:.2e}" + note)
    # (2) batch approximation quality
    k = KFAC(model)
    k.accumulate(x, y)
    fac = k.factors(); k.remove()
    g = per_example_grads(model, x, y)
    for layer in ("fc1", "fc2", "c1", "c2"):
        A, B = fac[layer]
        G = block_vec(g, *names[layer]).reshape(x.shape[0], -1)
        exact = G.T @ G / x.shape[0]
        kron = torch.kron(B, A)
        tr_ratio = float(kron.trace() / exact.trace())
        dcos = float(F.cosine_similarity(kron.diag(), exact.diag(), dim=0))
        ev_k = torch.linalg.eigvalsh(kron).clamp_min(0); ev_e = torch.linalg.eigvalsh(exact).clamp_min(0)
        print(f"(2) {layer}: n=64 trace ratio kron/exact = {tr_ratio:.3f}, diag cos = {dcos:.3f}, logdet(H+1) kron vs exact = {float((ev_k + 1).log().sum()):.3f} vs {float((ev_e + 1).log().sum()):.3f}")
    # (3) ASDL cross-check
    try:
        asdl = asdl_kron_factors(model_asdl, x, y)
        for layer in ("fc1", "fc2", "c1", "c2"):
            if layer in asdl:
                A, B = fac[layer]; A2, B2 = asdl[layer]
                Aw = A[: A2.shape[0], : A2.shape[1]]  # ASDL keeps the bias out of A; ours folds it in as the last row/column
                print(f"(3) {layer}: |A_w - A_asdl|/|A_w| = {float((Aw - A2).norm() / Aw.norm()):.2e}, |B - B_asdl|/|B| = {float((B - B2).norm() / B.norm()):.2e}")
            else:
                print(f"(3) {layer}: ASDL produced no kron factors")
    except Exception as e:  # noqa: BLE001
        print("(3) ASDL cross-check skipped:", type(e).__name__, str(e)[:120])


if __name__ == "__main__":
    main()
