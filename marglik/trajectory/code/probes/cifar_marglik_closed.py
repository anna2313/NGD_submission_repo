"""C3: closed-loop online marginal likelihood on a CIFAR-10 convnet (BatchNorm-free), with v-hat as the curvature.
Same protocol as T6g (laplace-torch style): small training subset so the prior binds, plain Adam, one prior precision
per parameter group entering the loss as sum_g delta_g/(2N) ||theta_g||^2 (sum-over-images likelihood convention, H = N F),
every `update_every` steps after `burnin` 50 warm-started Adam steps on log delta_g maximising the diagonal Laplace
evidence with curvature N F from a probe (eFIM or sampled-label MC Fisher) or N m v-hat from Adam. Arms: none, diag_gross,
diag_gross_data, diag_probe, diag_mc, fixed (--fixed_log10_delta)."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cifar_models import build_convnet, group_of_param  # noqa: E402
from cifar_shampoo_probe import (
    ConvNet,
    ConvShampoo,
    load_cifar,
    mat,
    per_example_factor_sums,
)  # noqa: E402
from kfac import kfac_factors, param_names_of_layer  # noqa: E402


def group_of(name: str) -> str:
    return group_of_param(name)


class DiagLaplace:
    def __init__(self, model, gid: dict, scale: float, diag_curv: torch.Tensor, dev):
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
            self.pieces.append(
                (g, scale * diag_curv[off : off + cnt].double().clamp_min(0))
            )
            off += cnt

    def logml(self, log_delta: torch.Tensor) -> torch.Tensor:
        d = log_delta.exp()
        val = (-0.5 * d * self.th2 + 0.5 * self.P * log_delta).sum()
        for g, h in self.pieces:
            val = val - 0.5 * (h + d[g]).log().sum()
        return val

    def gamma_over_P(self, log_delta: torch.Tensor) -> list[float]:
        d = log_delta.exp()
        gam = torch.zeros_like(self.P)
        for g, h in self.pieces:
            gam[g] += (h / (h + d[g])).sum()
        return (gam / self.P).tolist()


class KronLaplace(DiagLaplace):
    """Kronecker (Shampoo-factor) evidence for >= 2-D weights (outer sums of factor eigenvalues, scaled by tr L), diagonal for biases."""

    def __init__(
        self,
        model,
        gid: dict,
        scale: float,
        diag_curv: torch.Tensor,
        kron: dict,
        dev,
        diag_only: bool = False,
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


class KFACLaplace(DiagLaplace):
    """K-FAC evidence: each layer's weight block is A_w kron B, where A_w is kfac.py's activation factor with the folded
    bias row/column removed; biases and every other parameter are diagonal, in the same group as in training.

    Repair of review finding 3: the earlier version folded each bias into its weight's block and group, so the evidence
    gave biases the layer's precision while training shrank them with the shared `bias` precision (and the `bias` group
    was empty in the evidence). Now every parameter enters training and evidence with the same group; see
    `assert_same_groups`. `trace_match` rescales each weight block so its trace equals the exact eFIM-diagonal trace of
    that weight."""

    def __init__(
        self,
        model,
        gid: dict,
        scale: float,
        diag_curv: torch.Tensor,
        kfac: dict,
        layer_params: dict,
        dev,
        trace_match: bool = False,
    ):
        n_groups = len(set(gid.values()))
        self.th2 = torch.zeros(n_groups, dtype=torch.float64, device=dev)
        self.P = torch.zeros(n_groups, dtype=torch.float64, device=dev)
        self.pieces = []
        self.trace_ratio = {}
        weight_layer = {
            w: layer for layer, (w, _) in layer_params.items() if layer in kfac
        }
        off = 0
        for n, p in model.named_parameters():
            g = gid[group_of(n)]
            cnt = p.numel()
            self.th2[g] += float(p.detach().double().pow(2).sum())
            self.P[g] += cnt
            exact = diag_curv[off : off + cnt].double().clamp_min(0)
            if n in weight_layer:
                layer = weight_layer[n]
                A, B = kfac[layer]
                if layer_params[layer][1] is not None:
                    A = A[
                        :-1, :-1
                    ]  # drop the folded bias row/column: the bias is a separate diagonal piece below
                lamA = torch.linalg.eigvalsh(0.5 * (A + A.T)).clamp_min(0)
                lamB = torch.linalg.eigvalsh(0.5 * (B + B.T)).clamp_min(0)
                h = torch.outer(lamB, lamA).flatten()
                assert h.numel() == cnt, (n, h.numel(), cnt)
                self.trace_ratio[layer] = float(h.sum()) / max(
                    float(exact.sum()), 1e-30
                )
                if trace_match:
                    h = h * (float(exact.sum()) / max(float(h.sum()), 1e-30))
                self.pieces.append((g, scale * h))
            else:
                self.pieces.append((g, scale * exact))
            off += cnt


def assert_same_groups(obj: DiagLaplace, model, gid: dict) -> None:
    """Every parameter must carry the same group (precision) in the evidence as in the training prior, and every
    group must be non-empty. Raises AssertionError otherwise (review finding 3)."""
    n_groups = len(set(gid.values()))
    th2 = torch.zeros(n_groups, dtype=torch.float64)
    P = torch.zeros(n_groups, dtype=torch.float64)
    for n, p in model.named_parameters():
        g = gid[group_of(n)]
        th2[g] += float(p.detach().double().pow(2).sum())
        P[g] += p.numel()
    assert torch.equal(
        P, obj.P.cpu()
    ), f"parameter counts per group differ: training {P.tolist()} vs evidence {obj.P.cpu().tolist()}"
    assert torch.allclose(
        th2, obj.th2.cpu(), rtol=1e-9, atol=0
    ), "squared norms per group differ between training and evidence"
    assert bool((P > 0).all()), f"empty group in {P.tolist()}"
    assert sum(h.numel() for _, h in obj.pieces) == int(
        P.sum()
    ), "curvature pieces do not cover every parameter once"


def hyper_update(
    obj: DiagLaplace, log_delta: torch.Tensor, steps: int, lr: float
) -> torch.Tensor:
    ld = log_delta.clone().double().requires_grad_(True)
    opt = torch.optim.Adam([ld], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        (-obj.logml(ld)).backward()
        opt.step()
    return ld.detach()


def probe_diag(
    model, params, names, X, Y, n, gen, chunk, dev, sampled: bool
) -> torch.Tensor:
    def ex_loss(p, x1, y1):
        return F.cross_entropy(
            functional_call(model, p, (x1.unsqueeze(0),)), y1.unsqueeze(0)
        )

    per_ex = vmap(grad(ex_loss), in_dims=(None, 0, 0), chunk_size=chunk)
    numel = sum(p.numel() for p in params.values())
    sum_g2 = torch.zeros(numel, device=dev, dtype=torch.float64)
    idx = torch.randint(0, X.size(0), (n,), generator=gen).to(dev)
    for i in range(0, n, chunk):
        x, y = X[idx[i : i + chunk]], Y[idx[i : i + chunk]]
        if sampled:
            with torch.no_grad():
                y = torch.distributions.Categorical(logits=model(x)).sample()
        g = per_ex(params, x, y)
        flat = torch.cat([g[k].reshape(g[k].size(0), -1) for k in names], 1).double()
        sum_g2 += flat.pow(2).sum(0)
    return sum_g2 / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=4096)
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument(
        "--curvature",
        default="diag_gross",
        choices=[
            "none",
            "diag_gross",
            "diag_gross_data",
            "diag_squisher",
            "diag_probe",
            "diag_mc",
            "kron_probe",
            "kron_diag_probe",
            "kron_free",
            "kfac_probe",
            "kfac_mc",
            "kfac_tr_probe",
            "fixed",
            "diag_corrected",
        ],
    )
    ap.add_argument("--model", default="plain", choices=["plain", "ln", "fixup"])
    ap.add_argument("--optimizer", default="adam", choices=["adam", "shampoo"])
    ap.add_argument("--fixed_log10_delta", type=float, default=None)
    ap.add_argument(
        "--fixed_rule",
        default="global",
        choices=["global", "fanin"],
        help="fixed prior: one global delta, or delta_g = 10^fixed_log10_delta * fan_in_g per group (R5)",
    )
    ap.add_argument(
        "--fixed_group_json",
        default=None,
        help="fixed prior: JSON {group: log10 delta} for every group (R5 transfer control)",
    )
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--burnin", type=int, default=500)
    ap.add_argument("--update_every", type=int, default=500)
    ap.add_argument("--hyper_steps", type=int, default=50)
    ap.add_argument("--hyper_lr", type=float, default=0.1)
    ap.add_argument("--init_log_delta", type=float, default=0.0)
    ap.add_argument(
        "--curv_scale",
        type=float,
        default=1.0,
        help="multiply the evidence curvature by this factor",
    )
    ap.add_argument("--probe_n", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="probes/results/cifar_marglik_closed.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    (Xall, Yall), _ = load_cifar(dev)
    dgen = torch.Generator().manual_seed(1234)
    perm = torch.randperm(Xall.size(0), generator=dgen).to(dev)
    xv, yv = (
        Xall[perm[:5000]],
        Yall[perm[:5000]],
    )  # held-out validation (from the training set; test set untouched)
    xs, ys = (
        Xall[perm[5000 : 5000 + args.n_train]],
        Yall[perm[5000 : 5000 + args.n_train]],
    )
    N = args.n_train

    def mean_loss(model, X, Y) -> float:
        with torch.no_grad():
            tot = 0.0
            for i in range(0, X.size(0), 500):
                tot += float(
                    F.cross_entropy(
                        model(X[i : i + 500]), Y[i : i + 500], reduction="sum"
                    )
                )
            return tot / X.size(0)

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
    layer_params = param_names_of_layer(model)
    names = [n for n, _ in model.named_parameters()]
    groups = sorted({group_of(n) for n in names})
    gid = {g: i for i, g in enumerate(groups)}
    param_group = [gid[group_of(n)] for n in names]
    if args.optimizer == "shampoo":
        opt = ConvShampoo(
            model.named_parameters(), args.lr, 0.9, args.beta2, 1e-8, 0.0, 5, 1e-6, dev
        )
    else:
        opt = torch.optim.Adam(
            model.parameters(), lr=args.lr, betas=(0.9, args.beta2), eps=1e-8
        )
    if args.curvature == "kron_free" and args.optimizer != "shampoo":
        raise SystemExit("kron_free needs --optimizer shampoo")
    names2d = [n for n, p in model.named_parameters() if p.dim() >= 2]
    shapes = {
        n: tuple(mat(p).shape) for n, p in model.named_parameters() if p.dim() >= 2
    }
    log_delta = torch.full(
        (len(groups),), args.init_log_delta, dtype=torch.float64, device=dev
    )
    if args.curvature == "fixed":
        if args.fixed_group_json is not None:
            fixed = json.loads(args.fixed_group_json)
            if set(fixed) != set(groups):
                raise SystemExit(
                    f"--fixed_group_json groups {sorted(fixed)} != model groups {groups}"
                )
            for g, v in fixed.items():
                log_delta[gid[g]] = v * math.log(10)
        elif args.fixed_rule == "fanin":
            fan_in = {
                g: 1 for g in groups
            }  # 1-D groups (biases, scales, norms): fan-in 1
            for n, p in model.named_parameters():
                if p.dim() >= 2:
                    fan_in[group_of(n)] = p[0].numel()
            for g in groups:
                log_delta[gid[g]] = (
                    args.fixed_log10_delta + math.log10(fan_in[g])
                ) * math.log(10)
        else:
            log_delta.fill_(args.fixed_log10_delta * math.log(10))
    active = args.curvature != "none"
    v_data = [torch.zeros_like(p) for p in model.parameters()]
    history = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N, (args.m,), generator=gen).to(dev)
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xs[idx]), ys[idx])
        if active and args.curvature == "diag_gross_data":
            loss.backward()
            d = log_delta.exp().float()
            with torch.no_grad():
                for i, p in enumerate(model.parameters()):
                    v_data[i].mul_(args.beta2).addcmul_(
                        p.grad, p.grad, value=1 - args.beta2
                    )
                    p.grad.add_(p, alpha=float(d[param_group[i]]) / N)
        elif active:
            d = log_delta.exp().float()
            prior = sum(
                (d[param_group[i]] / (2 * N)) * p.pow(2).sum()
                for i, p in enumerate(model.parameters())
            )
            (loss + prior).backward()
        else:
            loss.backward()
        if args.optimizer == "shampoo":
            opt.step(args.lr)
        else:
            opt.step()
        if step % args.update_every == 0:
            rec = {
                "step": step,
                "val_loss": mean_loss(model, xv, yv),
                "val_acc": accuracy(model, xv, yv),
                "train_loss_full": mean_loss(model, xs, ys),
            }
            if active and step >= args.burnin and args.curvature != "fixed":
                params = {k: v.detach() for k, v in model.named_parameters()}
                bc2 = 1 - args.beta2**step
                kron = None
                kfac = None
                if args.curvature.startswith("kfac"):
                    sampled = args.curvature == "kfac_mc"
                    diag_curv = probe_diag(
                        model,
                        params,
                        names,
                        xs,
                        ys,
                        args.probe_n,
                        gen,
                        args.chunk,
                        dev,
                        sampled=sampled,
                    )
                    kfac = kfac_factors(
                        model,
                        xs,
                        ys,
                        args.probe_n,
                        args.chunk,
                        gen,
                        dev,
                        sampled=sampled,
                    )
                elif args.curvature in (
                    "diag_probe",
                    "diag_mc",
                    "kron_probe",
                    "kron_diag_probe",
                ):
                    diag_curv = probe_diag(
                        model,
                        params,
                        names,
                        xs,
                        ys,
                        args.probe_n,
                        gen,
                        args.chunk,
                        dev,
                        sampled=args.curvature == "diag_mc",
                    )
                    if args.curvature in ("kron_probe", "kron_diag_probe"):
                        acc = per_example_factor_sums(
                            model,
                            params,
                            names2d,
                            shapes,
                            xs,
                            ys,
                            args.probe_n,
                            gen,
                            args.chunk,
                            dev,
                        )
                        kron = {
                            k: {
                                "L": acc[k]["L"] / args.probe_n,
                                "R": acc[k]["R"] / args.probe_n,
                            }
                            for k in names2d
                        }
                elif args.curvature == "diag_gross_data":
                    diag_curv = (
                        args.m
                        * torch.cat([(vd / bc2).flatten() for vd in v_data]).double()
                    )
                elif args.optimizer == "shampoo":
                    diag_curv = (
                        args.m
                        * torch.cat(
                            [
                                (opt.state[n]["v"] / bc2).flatten()
                                for n, _ in model.named_parameters()
                            ]
                        ).double()
                    )
                    if args.curvature == "kron_free":
                        kron = {
                            n: {
                                "L": args.m * opt.state[n]["L"].double() / bc2,
                                "R": args.m * opt.state[n]["R"].double() / bc2,
                            }
                            for n in names2d
                        }
                else:
                    diag_curv = (
                        args.m
                        * torch.cat(
                            [
                                (opt.state[p]["exp_avg_sq"] / bc2).flatten()
                                for p in model.parameters()
                            ]
                        ).double()
                    )
                    if args.curvature == "diag_corrected":
                        diag_curv = diag_curv * (N - 1) / (N - args.m)
                    elif args.curvature == "diag_squisher":
                        diag_curv = diag_curv / args.m
                if kfac is not None:
                    obj = KFACLaplace(
                        model,
                        gid,
                        float(N) * args.curv_scale,
                        diag_curv,
                        kfac,
                        layer_params,
                        dev,
                        trace_match=args.curvature == "kfac_tr_probe",
                    )
                elif kron is not None:
                    obj = KronLaplace(
                        model,
                        gid,
                        float(N) * args.curv_scale,
                        diag_curv,
                        kron,
                        dev,
                        diag_only=args.curvature == "kron_diag_probe",
                    )
                else:
                    obj = DiagLaplace(
                        model, gid, float(N) * args.curv_scale, diag_curv, dev
                    )
                assert_same_groups(obj, model, gid)
                log_delta = hyper_update(
                    obj, log_delta, args.hyper_steps, args.hyper_lr
                )
                rec.update(
                    {
                        "log10_delta": (log_delta / math.log(10)).tolist(),
                        "gamma_over_P": obj.gamma_over_P(log_delta),
                        "logml": float(obj.logml(log_delta)),
                        "kfac_trace_ratio": getattr(obj, "trace_ratio", None),
                    }
                )
                print(
                    f"{args.curvature} step={step} val={rec['val_loss']:.4f} acc={rec['val_acc']:.3f} train={rec['train_loss_full']:.4f} log10 delta="
                    + " ".join(
                        f"{g}:{v:+.2f}" for g, v in zip(groups, rec["log10_delta"])
                    ),
                    flush=True,
                )
            else:
                print(
                    f"{args.curvature} step={step} val={rec['val_loss']:.4f} acc={rec['val_acc']:.3f} train={rec['train_loss_full']:.4f}",
                    flush=True,
                )
            history.append(rec)
    out = {
        "dataset": "cifar10",
        "model": f"{args.model}{args.width}",
        "optimizer": args.optimizer,
        "curvature": args.curvature,
        "tag": args.tag,
        "curv_scale": args.curv_scale,
        "hyper_lr": args.hyper_lr,
        "fixed_log10_delta": args.fixed_log10_delta,
        "fixed_rule": args.fixed_rule,
        "fixed_group_json": args.fixed_group_json,
        "N": N,
        "m": args.m,
        "steps": args.steps,
        "groups": groups,
        "seed": args.seed,
        "final_val_loss": mean_loss(model, xv, yv),
        "final_val_acc": accuracy(model, xv, yv),
        "final_train_loss": mean_loss(model, xs, ys),
        "final_log10_delta": (log_delta / math.log(10)).tolist() if active else None,
        "history": history,
        "seconds": time.time() - t0,
    }
    with open(args.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(
        f"RESULT {args.curvature} N={N} m={args.m} final val={out['final_val_loss']:.4f} acc={out['final_val_acc']:.3f} train={out['final_train_loss']:.4f} "
        + (
            (
                "log10 delta "
                + " ".join(
                    f"{g}:{v:+.2f}" for g, v in zip(groups, out["final_log10_delta"])
                )
            )
            if active
            else ""
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
