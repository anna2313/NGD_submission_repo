"""C3b: static evidence curve on the CIFAR convnet. Train at a fixed global prior precision (sum-over-images units), then at
the final weights evaluate the diagonal-Laplace log evidence over a grid of one global log10 delta with three curvatures
(probe eFIM, sampled-label MC Fisher, m v-hat) plus the per-group MacKay fixed point. Mirrors lm_marglik_evidence_curve.py.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cifar_marglik_closed import (
    DiagLaplace,
    KFACLaplace,
    group_of,
    probe_diag,
)  # noqa: E402
from cifar_models import build_convnet  # noqa: E402
from kfac import kfac_factors, param_names_of_layer  # noqa: E402
from cifar_shampoo_probe import load_cifar, mat, per_example_factor_sums  # noqa: E402


class KronLaplace(DiagLaplace):
    """Kronecker (Shampoo-factor) evidence for >= 2-D weights, diagonal for biases; same scale convention as DiagLaplace."""

    def __init__(
        self, model, gid, scale, diag_curv, kron, dev, diag_only: bool = False
    ):
        n_groups = len(set(gid.values()))
        self.th2 = torch.zeros(n_groups, dtype=torch.float64, device=dev)
        self.P = torch.zeros(n_groups, dtype=torch.float64, device=dev)
        self.pieces = []
        off = 0
        for n, p in model.named_parameters():
            g = gid[group_of(n)]
            cnt = p.numel()
            self.th2[g] += float(p.detach().double().pow(2).sum())
            self.P[g] += cnt
            if n in kron:
                L, R = kron[n]["L"], kron[n]["R"]
                if (
                    diag_only
                ):  # R6a: the Kronecker surrogate's own diagonal, diag(L) x diag(R) / tr L (same trace, no correlations)
                    lamL, lamR = torch.diagonal(L).clamp_min(0), torch.diagonal(
                        R
                    ).clamp_min(0)
                else:
                    lamL = torch.linalg.eigvalsh(0.5 * (L + L.T)).clamp_min(0)
                    lamR = torch.linalg.eigvalsh(0.5 * (R + R.T)).clamp_min(0)
                self.pieces.append(
                    (
                        g,
                        scale
                        * torch.outer(lamL, lamR).flatten()
                        / float(L.trace().clamp_min(1e-30)),
                    )
                )
            else:
                self.pieces.append(
                    (g, scale * diag_curv[off : off + cnt].double().clamp_min(0))
                )
            off += cnt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=4096)
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--fixed_log10_delta", type=float, default=1.0)
    ap.add_argument("--probe_n", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="plain", choices=["plain", "ln", "fixup"])
    ap.add_argument(
        "--kfac",
        action="store_true",
        help="also evaluate the K-FAC evidence (sampled labels)",
    )
    ap.add_argument(
        "--common_probe",
        action="store_true",
        help="R6a (REVIEW_9): Kronecker factors from the SAME examples as the eFIM diagonal, so per-layer traces agree exactly",
    )
    ap.add_argument(
        "--kron",
        action="store_true",
        help="also evaluate the Kronecker (Shampoo-factor) evidence from per-example factor sums",
    )
    ap.add_argument(
        "--out", default="probes/results/cifar_marglik_evidence_curve.jsonl"
    )
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    (Xall, Yall), _ = load_cifar(dev)
    perm = torch.randperm(
        Xall.size(0), generator=torch.Generator().manual_seed(1234)
    ).to(dev)
    xv, yv = Xall[perm[:5000]], Yall[perm[:5000]]
    xs, ys = (
        Xall[perm[5000 : 5000 + args.n_train]],
        Yall[perm[5000 : 5000 + args.n_train]],
    )
    N = args.n_train

    def mean_loss(model, X, Y) -> float:
        with torch.no_grad():
            return sum(
                float(
                    F.cross_entropy(
                        model(X[i : i + 500]), Y[i : i + 500], reduction="sum"
                    )
                )
                for i in range(0, X.size(0), 500)
            ) / X.size(0)

    def accuracy(model, X, Y) -> float:
        with torch.no_grad():
            return sum(
                float((model(X[i : i + 500]).argmax(1) == Y[i : i + 500]).sum())
                for i in range(0, X.size(0), 500)
            ) / X.size(0)

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    model = build_convnet(args.model, args.width).to(dev)
    model.train()
    names = [n for n, _ in model.named_parameters()]
    groups = sorted({group_of(n) for n in names})
    gid = {g: i for i, g in enumerate(groups)}
    param_group = [gid[group_of(n)] for n in names]
    opt = torch.optim.Adam(
        model.parameters(), lr=args.lr, betas=(0.9, args.beta2), eps=1e-8
    )
    delta = 10.0**args.fixed_log10_delta
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N, (args.m,), generator=gen).to(dev)
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xs[idx]), ys[idx])
        prior = sum((delta / (2 * N)) * p.pow(2).sum() for p in model.parameters())
        (loss + prior).backward()
        opt.step()
        if step % 1000 == 0:
            print(
                f"step {step} val {mean_loss(model, xv, yv):.4f} acc {accuracy(model, xv, yv):.3f} train {mean_loss(model, xs, ys):.4f}",
                flush=True,
            )
    params = {k: v.detach() for k, v in model.named_parameters()}
    bc2 = 1 - args.beta2**args.steps
    g_probe_state = (
        gen.get_state()
    )  # probe_diag and per_example_factor_sums both draw their indices first
    curvs = {
        "probe_ef": probe_diag(
            model,
            params,
            names,
            xs,
            ys,
            args.probe_n,
            gen,
            args.chunk,
            dev,
            sampled=False,
        ),
        "mc_fisher": probe_diag(
            model,
            params,
            names,
            xs,
            ys,
            args.probe_n,
            gen,
            args.chunk,
            dev,
            sampled=True,
        ),
        "m_vhat": args.m
        * torch.cat(
            [(opt.state[p]["exp_avg_sq"] / bc2).flatten() for p in model.parameters()]
        ).double(),
    }
    k = 1
    while k < args.m:
        curvs["squisher" if k == 1 else f"squisher_x{k}"] = curvs["m_vhat"] * (
            k / args.m
        )
        k *= 2
    theta = torch.cat([p.detach().flatten() for p in model.parameters()]).double()
    gidx = torch.cat(
        [
            torch.full((p.numel(),), param_group[i], dtype=torch.long)
            for i, p in enumerate(model.parameters())
        ]
    ).to(dev)
    th2_g = torch.zeros(len(groups), dtype=torch.float64, device=dev).index_add_(
        0, gidx, theta.pow(2)
    )
    P_g = torch.zeros(len(groups), dtype=torch.float64, device=dev).index_add_(
        0, gidx, torch.ones_like(theta)
    )
    grid = [x / 2 for x in range(-2, 15)]  # log10 delta -1 .. 7
    out = {
        "model": args.model,
        "seed": args.seed,
        "fixed_log10_delta": args.fixed_log10_delta,
        "final_val": mean_loss(model, xv, yv),
        "final_acc": accuracy(model, xv, yv),
        "final_train": mean_loss(model, xs, ys),
        "groups": groups,
        "log10_theta2_over_P": (th2_g / P_g).log10().tolist(),
        "curves": {},
        "fixed_point": {},
    }
    objs = {
        name: DiagLaplace(model, gid, float(N), c, dev) for name, c in curvs.items()
    }
    if args.kron:
        names2d = [n for n, p in model.named_parameters() if p.dim() >= 2]
        shapes = {
            n: tuple(mat(p).shape) for n, p in model.named_parameters() if p.dim() >= 2
        }
        gk = gen
        if args.common_probe:
            gk = torch.Generator()
            gk.set_state(g_probe_state)
        acc = per_example_factor_sums(
            model, params, names2d, shapes, xs, ys, args.probe_n, gk, args.chunk, dev
        )
        kron = {
            k: {"L": acc[k]["L"] / args.probe_n, "R": acc[k]["R"] / args.probe_n}
            for k in names2d
        }
        off, tc = 0, {}
        for n_, p_ in model.named_parameters():
            if (
                n_ in kron
            ):  # trace of the eFIM diagonal over this weight vs tr L (= tr R) of its factors
                tc[n_] = [
                    float(curvs["probe_ef"][off : off + p_.numel()].sum()),
                    float(kron[n_]["L"].trace()),
                    float(kron[n_]["R"].trace()),
                ]
            off += p_.numel()
        out["trace_check"] = tc
        out["common_probe"] = bool(args.common_probe)
        objs["kron_probe"] = KronLaplace(
            model, gid, float(N), curvs["probe_ef"], kron, dev
        )
        curvs["kron_probe"] = curvs["probe_ef"]
        objs["kron_diag_probe"] = KronLaplace(
            model, gid, float(N), curvs["probe_ef"], kron, dev, diag_only=True
        )  # R6a
        curvs["kron_diag_probe"] = curvs["probe_ef"]
    if args.kfac:
        kf = kfac_factors(
            model, xs, ys, args.probe_n, args.chunk, gen, dev, sampled=True
        )
        objs["kfac_mc"] = KFACLaplace(
            model,
            gid,
            float(N),
            curvs["mc_fisher"],
            kf,
            param_names_of_layer(model),
            dev,
        )
        curvs["kfac_mc"] = curvs["mc_fisher"]
    for name, obj in objs.items():
        c = curvs[name]
        curve = []
        for l10 in grid:
            ld = torch.full(
                (len(groups),), l10 * math.log(10), dtype=torch.float64, device=dev
            )
            curve.append(
                {
                    "log10_delta": l10,
                    "logml": float(obj.logml(ld)),
                    "gamma_over_P": obj.gamma_over_P(ld),
                }
            )
        out["curves"][name] = curve
        best = max(curve, key=lambda r: r["logml"])
        ld = torch.full((len(groups),), math.log(10.0), dtype=torch.float64, device=dev)
        for it in range(
            5000
        ):  # MacKay iteration to convergence (REVIEW_9: 30 iterations are not a certificate)
            gam = (
                torch.tensor(obj.gamma_over_P(ld), dtype=torch.float64, device=dev)
                * obj.P
            )
            new = (gam / th2_g).clamp_min(1e-30).log()
            done = float((new - ld).abs().max()) < 1e-10
            ld = new
            if done:
                break
        gam = (
            torch.tensor(obj.gamma_over_P(ld), dtype=torch.float64, device=dev) * obj.P
        )
        out["fixed_point"][name] = (ld / math.log(10)).tolist()
        out.setdefault("fixed_point_residual_log", {})[name] = float(
            ((gam / th2_g).clamp_min(1e-30).log() - ld).abs().max()
        )
        out.setdefault("fixed_point_iters", {})[name] = it + 1
        print(
            f"{name}: evidence peak at global log10 delta {best['log10_delta']:+.1f} (gamma/P max {max(best['gamma_over_P']):.3f}); per-group fixed point log10 delta "
            + " ".join(
                f"{g}:{v:+.2f}" for g, v in zip(groups, out["fixed_point"][name])
            ),
            flush=True,
        )
        print(
            "   "
            + " ".join(f"{r['log10_delta']:+.1f}:{r['logml']:.0f}" for r in curve),
            flush=True,
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(
        f"RESULT fixed log10 delta {args.fixed_log10_delta:g}: val {out['final_val']:.4f} acc {out['final_acc']:.3f} train {out['final_train']:.4f}; log10 ||theta||^2/P "
        + " ".join(f"{g}:{v:+.2f}" for g, v in zip(groups, out["log10_theta2_over_P"])),
        flush=True,
    )


if __name__ == "__main__":
    main()
