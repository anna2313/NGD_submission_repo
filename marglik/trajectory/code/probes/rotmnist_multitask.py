"""T5 / T6b: mixed-scale multi-task on rotated MNIST.

Shared LeNet trunk, a class head (cross-entropy) and an angle head (lambda * MSE on the angle scaled to [-1, 1]).
lambda sets the loss-scale gap directly (degrees^2 would be lambda = max_deg^2 = 2025).

Methods
  summed   Adam on L_c + lambda L_a                                   (v = EMA (g_c + g_a)^2: per-task sum + cross term)
  nocross  summed first moment, v = EMA g_c^2 + EMA g_a^2              (identical to summed except the cross term)
  adatask  per-task m_k, v_k; update sum_k m_k / sqrt(v_k)             (per-task scale invariance in the numerator too)
  kendall  learned log-variances s_k: e^{-s_c} L_c + s_c/2 + e^{-s_a} lambda L_a / 2 + s_a/2  (marginal-likelihood view)

Probe (per-example per-task gradients on 2048 training examples): per-coordinate cross term, conflict fraction,
per-task targets, dominance of the angle task in the shared trunk, and v-hat vs target.

T6b (adatask, seed 0, checkpoints): diagonal Laplace marginal likelihood with per-task curvature from the probe
Fisher (F_c, F_a) versus from the per-task second moments (m v_c, m v_a / (4 lambda^2)); prior precision delta and
observation noise sigma^2 by (1) the closed-form fixed point and (2) 50 Adam steps on the log marginal likelihood.
Convention as in laplace-torch (Immer et al. 2021): curvature computed at unit noise and scaled by 1/sigma^2, so the
fixed point is sigma^2 = |r|^2 / (N - gamma_a) and delta = gamma / |theta|^2; the Adam rule optimises the same objective.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torch.func import functional_call, grad, vmap


class RotNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 10, 5)
        self.conv2 = nn.Conv2d(10, 20, 5)
        self.fc = nn.Linear(320, 50)
        self.head_c = nn.Linear(50, 10)
        self.head_a = nn.Linear(50, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.max_pool2d(F.relu(self.conv1(x)), 2)
        h = F.max_pool2d(F.relu(self.conv2(h)), 2)
        h = F.relu(self.fc(h.flatten(1)))
        return self.head_c(h), self.head_a(h).squeeze(-1)


TRUNK = ("conv1", "conv2", "fc")


def make_rotmnist(root: str, n: int, seed: int, train: bool, max_deg: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ds = torchvision.datasets.MNIST(root=root, train=train, download=False)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:n]
    imgs = ds.data[idx].float().div(255.0).unsqueeze(1)
    deg = (torch.rand(n, generator=g) * 2 - 1) * max_deg
    rad = deg * math.pi / 180
    c, s, z = rad.cos(), rad.sin(), torch.zeros(n)
    theta = torch.stack([torch.stack([c, -s, z], 1), torch.stack([s, c, z], 1)], 1)
    grid = F.affine_grid(theta, list(imgs.shape), align_corners=False)
    x = F.grid_sample(imgs, grid, align_corners=False, padding_mode="zeros")
    return x.sub(0.1307).div(0.3081), ds.targets[idx].clone(), deg / max_deg


def losses(model: nn.Module, x, yc, ya, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    logits, ang = model(x)
    return F.cross_entropy(logits, yc), lam * F.mse_loss(ang, ya)


def per_example_grads(model: nn.Module, x, yc, ya, lam: float, chunk: int) -> tuple[dict, torch.Tensor, torch.Tensor]:
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss_c(p, xi, yi):
        return F.cross_entropy(functional_call(model, p, (xi.unsqueeze(0),))[0], yi.unsqueeze(0))

    def loss_a(p, xi, yi):
        return lam * (functional_call(model, p, (xi.unsqueeze(0),))[1][0] - yi) ** 2

    gc = vmap(grad(loss_c), in_dims=(None, 0, 0), chunk_size=chunk)(params, x, yc)
    ga = vmap(grad(loss_a), in_dims=(None, 0, 0), chunk_size=chunk)(params, x, ya)
    names = list(params)
    flat_c = torch.cat([gc[k].reshape(x.size(0), -1) for k in names], 1).double()
    flat_a = torch.cat([ga[k].reshape(x.size(0), -1) for k in names], 1).double()
    return params, flat_c, flat_a


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.double(), b.double(), dim=0))


def probe_stats(flat_c, flat_a, m: int, trunk_mask: torch.Tensor, v_total=None, v_c=None, v_a=None) -> dict:
    n = flat_c.size(0)
    c = 1.0 / m
    gbar_c, gbar_a = flat_c.mean(0), flat_a.mean(0)
    F_c, F_a = flat_c.pow(2).mean(0), flat_a.pow(2).mean(0)
    C = (flat_c * flat_a).mean(0)
    # unbiased gbar^2 and gbar_c gbar_a
    gsq_c = (n * gbar_c.pow(2) - F_c) / (n - 1)
    gsq_a = (n * gbar_a.pow(2) - F_a) / (n - 1)
    gca = (n * gbar_c * gbar_a - C) / (n - 1)
    t_c = c * (F_c - gsq_c) + gsq_c
    t_a = c * (F_a - gsq_a) + gsq_a
    cross = 2 * (c * (C - gca) + gca)
    tm = trunk_mask
    diag = (t_c + t_a)[tm]
    out = {
        "trunk": {
            "abs_cross_over_diag": float(cross[tm].abs().sum() / diag.sum()),
            "signed_cross_over_diag": float(cross[tm].sum() / diag.sum()),
            "conflict_frac": float((gca[tm] < 0).double().mean()),
            "conflict_weighted": float(gca[tm].clamp(max=0).abs().sum() / gca[tm].abs().sum().clamp_min(1e-30)),
            "dominance_norm": float(t_a[tm].norm() / t_c[tm].norm()),
            "dominance_trace": float(t_a[tm].sum() / t_c[tm].sum()),
            "signal_share_c": float(gsq_c[tm].sum() / t_c[tm].sum()),
            "signal_share_a": float(gsq_a[tm].sum() / t_a[tm].sum()),
            "cos_tc_ta": cos(t_c[tm], t_a[tm]),
        },
        "all": {"dominance_trace": float(t_a.sum() / t_c.sum()), "abs_cross_over_diag": float(cross.abs().sum() / (t_c + t_a).sum())},
    }
    if v_total is not None:
        tgt = t_c + t_a + cross
        out["fit"] = {"cos_v_target_trunk": cos(v_total[tm], tgt[tm]), "log10_v_over_target_trunk": math.log10(float(v_total[tm].norm() / tgt[tm].norm())),
                      "cos_v_diag_trunk": cos(v_total[tm], diag)}
    if v_c is not None:
        out["fit"] = {"cos_vc_tc_trunk": cos(v_c[tm], t_c[tm]), "cos_va_ta_trunk": cos(v_a[tm], t_a[tm]),
                      "log10_vc_over_tc_trunk": math.log10(float(v_c[tm].norm() / t_c[tm].norm())), "log10_va_over_ta_trunk": math.log10(float(v_a[tm].norm() / t_a[tm].norm())),
                      "dominance_v_trunk": float(v_a[tm].norm() / v_c[tm].norm())}
    return out, (F_c, F_a)


def marglik(Fc: torch.Tensor, Fa_unit: torch.Tensor, theta: torch.Tensor, r2: float, N: int, ce_mean: float, iters: int = 30, adam_steps: int = 50, init: tuple | None = None) -> dict:
    """Diagonal Laplace with curvature H = N Fc + N Fa_unit / sigma^2 + delta (laplace-torch convention). Returns both update rules."""
    P = theta.numel()
    th2 = float(theta.pow(2).sum())
    Fc, Fa_unit = Fc.double(), Fa_unit.double()

    def gammas(delta: float, s2: float):
        Ha = N * Fa_unit / s2
        H = N * Fc + Ha
        return float((H / (H + delta)).sum()), float((Ha / (H + delta)).sum())

    delta, s2 = 1.0, r2 / N
    for _ in range(iters):
        g, ga = gammas(delta, s2)
        s2 = r2 / max(N - ga, 1.0)
        delta = g / th2
    g, ga = gammas(delta, s2)
    fixed = {"delta": delta, "sigma2": s2, "gamma": g, "gamma_a": ga}

    def logml(ld: torch.Tensor, ls2: torch.Tensor) -> torch.Tensor:
        d, s = ld.exp(), ls2.exp()
        H = N * Fc + N * Fa_unit / s + d
        return -N * ce_mean - (r2 / (2 * s) + 0.5 * N * ls2) - 0.5 * d * th2 + 0.5 * P * ld - 0.5 * H.log().sum()

    ld = torch.tensor(0.0 if init is None else init[0], dtype=torch.float64, requires_grad=True)
    ls2 = torch.tensor(math.log(r2 / N) if init is None else init[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([ld, ls2], lr=0.1)
    for _ in range(adam_steps if init is not None else 300):
        opt.zero_grad()
        (-logml(ld, ls2)).backward()
        opt.step()
    ad = {"delta": float(ld.exp()), "sigma2": float(ls2.exp())}
    ad["gamma"], ad["gamma_a"] = gammas(ad["delta"], ad["sigma2"])
    ad["logml"] = float(logml(ld.detach(), ls2.detach()))
    ad["init_next"] = (float(ld), float(ls2))
    fixed["logml"] = float(logml(torch.tensor(math.log(delta), dtype=torch.float64), torch.tensor(math.log(s2), dtype=torch.float64)))
    return {"fixed_point": fixed, "adam": ad}


def run(method: str, lam: float, m: int, seed: int, args, data, dev, probe, marglik_ckpts: list[int]) -> dict:
    x, yc, ya, xt, yct, yat = data
    px, pyc, pya = probe
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed * 31 + m)
    model = RotNet().to(dev)
    params = list(model.parameters())
    names = [n for n, _ in model.named_parameters()]
    trunk_mask = torch.cat([torch.full((p.numel(),), n.split(".")[0] in TRUNK) for n, p in model.named_parameters()]).to(dev)
    b1, b2, eps, lr = 0.9, 0.999, 1e-8, args.lr
    s_log = torch.zeros(2, device=dev, requires_grad=(method == "kendall"))
    opt = None
    if method == "summed":
        opt = torch.optim.Adam(params, lr=lr, betas=(b1, b2), eps=eps)
    elif method == "kendall":
        opt = torch.optim.Adam([{"params": params}, {"params": [s_log], "lr": args.s_lr if args.s_lr else lr}], lr=lr, betas=(b1, b2), eps=eps)
    mom = [torch.zeros_like(p) for p in params]
    mom_k = [[torch.zeros_like(p) for p in params] for _ in range(2)]
    sec_k = [[torch.zeros_like(p) for p in params] for _ in range(2)]
    ckpt_results = []
    warm: dict = {}
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randperm(x.size(0), generator=gen)[:m].to(dev)
        lc, la = losses(model, x[idx], yc[idx], ya[idx], lam)
        if method == "summed":
            opt.zero_grad(set_to_none=True)
            (lc + la).backward()
            opt.step()
        elif method == "kendall":
            opt.zero_grad(set_to_none=True)
            (torch.exp(-s_log[0]) * lc + s_log[0] / 2 + 0.5 * torch.exp(-s_log[1]) * la + s_log[1] / 2).backward()
            opt.step()
        else:
            gc = torch.autograd.grad(lc, params, retain_graph=True, allow_unused=True)
            ga = torch.autograd.grad(la, params, allow_unused=True)
            gc = [torch.zeros_like(p) if g is None else g for g, p in zip(gc, params)]
            ga = [torch.zeros_like(p) if g is None else g for g, p in zip(ga, params)]
            with torch.no_grad():
                for i, p in enumerate(params):
                    for k, g in enumerate((gc[i], ga[i])):
                        mom_k[k][i].mul_(b1).add_(g, alpha=1 - b1)
                        sec_k[k][i].mul_(b2).add_(g.pow(2), alpha=1 - b2)
                    bc1, bc2 = 1 - b1**step, 1 - b2**step
                    if method == "nocross":
                        mom[i].mul_(b1).add_(gc[i] + ga[i], alpha=1 - b1)
                        v = (sec_k[0][i] + sec_k[1][i]) / bc2
                        p.add_(mom[i] / bc1 / (v.sqrt() + eps), alpha=-lr)
                    else:  # adatask
                        upd = sum(mom_k[k][i] / bc1 / ((sec_k[k][i] / bc2).sqrt() + eps) for k in range(2))
                        p.add_(upd, alpha=-lr)
        if method == "adatask" and step in marglik_ckpts:
            ckpt_results.append({"step": step, **marglik_stage(model, px, pyc, pya, lam, m, x, yc, ya, sec_k, step, b2, args, dev, warm)})
    with torch.no_grad():
        logits, ang = model(xt)
        acc = float((logits.argmax(1) == yct).float().mean())
        mae_deg = float((ang - yat).abs().mean() * args.max_deg)
    rec = {"method": method, "lam": lam, "m": m, "seed": seed, "s_lr": args.s_lr, "acc": acc, "mae_deg": mae_deg, "seconds": time.time() - t0}
    if method == "kendall":
        rec["s_log"] = s_log.detach().tolist()
    # probe at the end
    _, flat_c, flat_a = per_example_grads(model, px, pyc, pya, lam, args.chunk)
    bc2 = 1 - b2**args.steps
    if method == "summed":
        v_total = torch.cat([opt.state[p]["exp_avg_sq"].flatten() for p in params]).double() / bc2
        st, _ = probe_stats(flat_c, flat_a, m, trunk_mask, v_total=v_total)
    elif method in ("nocross", "adatask"):
        v_c = torch.cat([t.flatten() for t in sec_k[0]]).double() / bc2
        v_a = torch.cat([t.flatten() for t in sec_k[1]]).double() / bc2
        st, _ = probe_stats(flat_c, flat_a, m, trunk_mask, v_c=v_c, v_a=v_a)
    else:
        st, _ = probe_stats(flat_c, flat_a, m, trunk_mask)
    rec["probe"] = st
    if ckpt_results:
        rec["marglik"] = ckpt_results
    return rec


def marglik_stage(model, px, pyc, pya, lam, m, x, yc, ya, sec_k, step, b2, args, dev, warm: dict) -> dict:
    _, flat_c, flat_a = per_example_grads(model, px, pyc, pya, lam, args.chunk)
    F_c = flat_c.pow(2).mean(0)
    Fa_unit = (flat_a / (2 * lam)).pow(2).mean(0)
    bc2 = 1 - b2**step
    v_c = torch.cat([t.flatten() for t in sec_k[0]]).double() / bc2
    v_a = torch.cat([t.flatten() for t in sec_k[1]]).double() / bc2
    theta = torch.cat([p.detach().flatten() for p in model.parameters()]).double()
    with torch.no_grad():
        sub = slice(0, args.marglik_n)
        logits, ang = model(x[sub])
        ce_mean = float(F.cross_entropy(logits, yc[sub]))
        r2 = float((ang.double() - ya[sub].double()).pow(2).sum()) * (x.size(0) / args.marglik_n)
    N = x.size(0)
    ref = marglik(F_c, Fa_unit, theta, r2, N, ce_mean, init=warm.get("ref"))
    free = marglik(m * v_c, m * v_a / (4 * lam**2), theta, r2, N, ce_mean, init=warm.get("free"))
    warm["ref"], warm["free"] = ref["adam"].pop("init_next"), free["adam"].pop("init_next")
    # noise scale per task on the probe (trace ratio), for the m << B condition
    gbar_c, gbar_a = flat_c.mean(0), flat_a.mean(0)
    n = flat_c.size(0)
    B_c = float(((F_c - gbar_c.pow(2)).sum()) / ((n * gbar_c.pow(2) - F_c) / (n - 1)).sum().clamp_min(1e-30))
    F_a = flat_a.pow(2).mean(0)
    B_a = float(((F_a - gbar_a.pow(2)).sum()) / ((n * gbar_a.pow(2) - F_a) / (n - 1)).sum().clamp_min(1e-30))
    out = {"ref": ref, "free": free, "B_c": B_c, "B_a": B_a, "cos_vc_Fc": cos(m * v_c, F_c), "cos_va_Fa": cos(m * v_a / (4 * lam**2), Fa_unit),
           "log10_vc_over_Fc": math.log10(float((m * v_c).norm() / F_c.norm())), "log10_va_over_Fa": math.log10(float((m * v_a / (4 * lam**2)).norm() / Fa_unit.norm()))}
    for rule in ("fixed_point", "adam"):
        out[f"log10_delta_ratio_{rule}"] = math.log10(free[rule]["delta"] / ref[rule]["delta"])
        out[f"log10_sigma2_ratio_{rule}"] = math.log10(free[rule]["sigma2"] / ref[rule]["sigma2"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="./data")
    ap.add_argument("--max_deg", type=float, default=45.0)
    ap.add_argument("--lams", type=float, nargs="+", default=[1.0, 30.0, 1000.0])
    ap.add_argument("--batches", type=int, nargs="+", default=[8, 64])
    ap.add_argument("--methods", nargs="+", default=["summed", "nocross", "adatask", "kendall"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--marglik_ckpts", type=int, nargs="+", default=[500, 1000, 2000, 3000])
    ap.add_argument("--marglik_n", type=int, default=10000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--s_lr", type=float, default=None, help="learning rate for the kendall log-variances (default: same as --lr)")
    ap.add_argument("--probe_n", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--out", default="probes/results/rotmnist_multitask.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    x, yc, ya = make_rotmnist(args.data_root, 60000, 0, True, args.max_deg)
    xt, yct, yat = make_rotmnist(args.data_root, 10000, 1, False, args.max_deg)
    data = tuple(t.to(dev) for t in (x, yc, ya, xt, yct, yat))
    pidx = torch.randperm(60000, generator=torch.Generator().manual_seed(123))[: args.probe_n]
    probe = tuple(t[pidx] for t in data[:3])
    for lam in args.lams:
        for m in args.batches:
            for method in args.methods:
                for seed in args.seeds:
                    ck = args.marglik_ckpts if (method == "adatask" and seed == args.seeds[0]) else []
                    r = run(method, lam, m, seed, args, data, dev, probe, ck)
                    with open(args.out, "a") as fh:
                        fh.write(json.dumps(r) + "\n")
                    tr = r["probe"]["trunk"]
                    extra = ""
                    if "marglik" in r:
                        last = r["marglik"][-1]
                        extra = f" | marglik d_ratio={last['log10_delta_ratio_fixed_point']:+.2f} s2_ratio={last['log10_sigma2_ratio_fixed_point']:+.2f} B_c={last['B_c']:.0f} B_a={last['B_a']:.0f}"
                    print(f"RESULT lam={lam:g} m={m} {method:8s} seed={seed} acc={r['acc']:.4f} mae={r['mae_deg']:.2f}deg dom={tr['dominance_trace']:.2f} "
                          f"cross={tr['signed_cross_over_diag']:+.3f} |cross|={tr['abs_cross_over_diag']:.3f} conflict={tr['conflict_frac']:.2f} t={r['seconds']:.0f}s{extra}", flush=True)


if __name__ == "__main__":
    main()
