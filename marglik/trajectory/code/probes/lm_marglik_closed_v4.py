"""T6g (v4 = v3 with the prior in the SAME sum-over-tokens convention as the evidence: delta/(2 N R) ||theta||^2): closed-loop online marginal likelihood crossed over curvature structure, curvature source and optimizer.

Small WikiText-103 subset (N sequences). Prior = sum_g delta_g/(2N) ||theta_g||^2 in the training loss (coupled L2),
one precision per parameter group. Every `update_every` steps after burn-in: diagonal or Kronecker-factored Laplace at
the current weights, 50 warm-started Adam hyper-steps on log delta_g, continue training with the new delta_g.

  --optimizer  adam | shampoo | muon      (plain Adam; minimal Shampoo; Muon; no decoupled weight decay)
  --curvature  none | diag_free | diag_probe | kron_free | kron_probe
     diag_free  : m * v-hat of the optimizer (Adam's v; Shampoo/Muon keep an Adam v for grafting)
     diag_probe : per-sequence empirical Fisher diagonal from a probe of `probe_n` sequences
     kron_free  : 2-D params: Shampoo's own m * L, m * R  (only with --optimizer shampoo); 1-D params diag_free
     kron_probe : 2-D params: per-sequence factor sums F_L, F_R from the probe; 1-D params diag_probe
Kronecker Laplace for a 2-D param: F ~ (R (x) L) / tr(L), so the eigenvalues of N R_ctx^2 F are
N R_ctx^2 lambda_i(L) lambda_j(R) / tr(L); log-det and gamma are outer sums over the eigenvalues.
"""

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
REPO = HERE.parent if (HERE.parent / "language_model_experiments").exists() else Path.cwd()
sys.path.insert(0, str(REPO))
from lm_data_ext import load_lm_datasets  # noqa: E402
from language_model_experiments.models import build_model  # noqa: E402
from lm_optimizers_compare import Muon  # noqa: E402
from lm_probe_size import group_of, sample_windows  # noqa: E402
from lm_shampoo_probe import Shampoo  # noqa: E402
from noise_scale_utils import direct_B, implied_B_trace  # noqa: E402


def probe_sums(model, params, names, names2d, shapes, xs, ys, n, gen, chunk, dev, want_kron: bool, sampled: bool = False):
    """Per-sequence gradient sums on n sequences of the small set: diag (sum g, sum g^2) and optional Kronecker factor sums."""

    def seq_loss(p, x1, y1):
        return F.cross_entropy(functional_call(model, p, (x1.unsqueeze(0),))[0], y1)

    per_seq = vmap(grad(seq_loss), in_dims=(None, 0, 0), chunk_size=chunk)
    numel = sum(p.numel() for p in params.values())
    sum_g2 = torch.zeros(numel, device=dev, dtype=torch.float64)
    kron = {k: {"L": torch.zeros(shapes[k][0], shapes[k][0], device=dev, dtype=torch.float64), "R": torch.zeros(shapes[k][1], shapes[k][1], device=dev, dtype=torch.float64)} for k in names2d} if want_kron else {}
    idx = torch.randint(0, xs.size(0), (n,), generator=gen).to(dev)
    x, y = xs[idx], ys[idx]
    for i in range(0, n, chunk):
        yc = y[i : i + chunk]
        if sampled:  # Monte-Carlo Fisher: labels drawn from the model's own predictive distribution
            with torch.no_grad():
                lg = model(x[i : i + chunk])
                yc = torch.distributions.Categorical(logits=lg).sample()
        g = per_seq(params, x[i : i + chunk], yc)
        flat = torch.cat([g[k].reshape(g[k].size(0), -1) for k in names], 1).double()
        sum_g2 += flat.pow(2).sum(0)
        if want_kron:
            for k in names2d:
                Gk = g[k].double()
                kron[k]["L"] += torch.einsum("boi,bpi->op", Gk, Gk)
                kron[k]["R"] += torch.einsum("boi,boj->ij", Gk, Gk)
    return sum_g2 / n, {k: {"L": v["L"] / n, "R": v["R"] / n} for k, v in kron.items()}


def trace_probe(model, params, names, xs, ys, n, gen, chunk, dev) -> dict:
    """R7-5: tr F and the unbiased |gbar|^2 of a per-sequence probe at the current weights (separate generator, so the
    training stream is unchanged); the inputs of the exact trace inversion."""

    def seq_loss(p, x1, y1):
        return F.cross_entropy(functional_call(model, p, (x1.unsqueeze(0),))[0], y1)

    per_seq = vmap(grad(seq_loss), in_dims=(None, 0, 0), chunk_size=chunk)
    numel = sum(p.numel() for p in params.values())
    sum_g = torch.zeros(numel, device=dev, dtype=torch.float64)
    sum_g2 = torch.zeros(numel, device=dev, dtype=torch.float64)
    idx = torch.randint(0, xs.size(0), (n,), generator=gen).to(dev)
    x, y = xs[idx], ys[idx]
    for i in range(0, n, chunk):
        g = per_seq(params, x[i : i + chunk], y[i : i + chunk])
        flat = torch.cat([g[k].reshape(g[k].size(0), -1) for k in names], 1).double()
        sum_g += flat.sum(0)
        sum_g2 += flat.pow(2).sum(0)
    fisher = sum_g2 / n
    gsq = (n * (sum_g / n).pow(2) - fisher) / (n - 1)
    return {"tr_F": float(fisher.sum()), "sum_gbar_sq_unbiased": float(gsq.sum())}


class LaplaceObjective:
    """Builds the pieces of the log marginal likelihood for per-group delta: either all-diagonal, or Kronecker for 2-D params."""

    def __init__(self, model, groups, gid, scale, diag_curv: torch.Tensor, kron: dict | None, dev):
        self.n_groups = len(groups)
        self.pieces = []  # (group index, kind, data)
        off = 0
        th2 = torch.zeros(self.n_groups, dtype=torch.float64, device=dev)
        P = torch.zeros(self.n_groups, dtype=torch.float64, device=dev)
        for n, p in model.named_parameters():
            g = gid[group_of(n)]
            cnt = p.numel()
            th2[g] += float(p.detach().double().pow(2).sum())
            P[g] += cnt
            if kron is not None and n in kron:
                L, Rm = kron[n]["L"], kron[n]["R"]
                lamL = torch.linalg.eigvalsh(0.5 * (L + L.T)).clamp_min(0)
                lamR = torch.linalg.eigvalsh(0.5 * (Rm + Rm.T)).clamp_min(0)
                trL = float(L.trace().clamp_min(1e-30))
                h = scale * torch.outer(lamL, lamR).flatten() / trL
                self.pieces.append((g, h))
            else:
                self.pieces.append((g, scale * diag_curv[off : off + cnt].double().clamp_min(0)))
            off += cnt
        self.th2, self.P = th2, P

    def logml(self, log_delta: torch.Tensor) -> torch.Tensor:
        d = log_delta.exp()
        val = (-0.5 * d * self.th2 + 0.5 * self.P * log_delta).sum()
        for g, h in self.pieces:
            val = val - 0.5 * (h + d[g]).log().sum()
        return val

    def gamma_over_P(self, log_delta: torch.Tensor) -> list[float]:
        d = log_delta.exp()
        gam = torch.zeros(self.n_groups, dtype=torch.float64, device=d.device)
        for g, h in self.pieces:
            gam[g] += (h / (h + d[g])).sum()
        return (gam / self.P).tolist()


def hyper_update(obj: LaplaceObjective, log_delta: torch.Tensor, steps: int, lr: float) -> torch.Tensor:
    ld = log_delta.clone().double().requires_grad_(True)
    opt = torch.optim.Adam([ld], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        (-obj.logml(ld)).backward()
        opt.step()
    return ld.detach()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wikitext103")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--n_train", type=int, default=8192)
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--optimizer", default="adam", choices=["adam", "shampoo", "muon"])
    ap.add_argument("--curvature", default="diag_free", choices=["none", "diag_free", "diag_probe", "kron_free", "kron_probe", "diag_mc", "kron_mc", "fixed"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--burnin", type=int, default=500)
    ap.add_argument("--update_every", type=int, default=500)
    ap.add_argument("--hyper_steps", type=int, default=50)
    ap.add_argument("--hyper_lr", type=float, default=0.1)
    ap.add_argument("--init_log_delta", type=float, default=0.0)
    ap.add_argument("--fixed_log10_delta", type=float, default=None, help="with --curvature fixed: keep every group at this log10 delta (oracle control)")
    ap.add_argument("--tag", default="", help="free label stored in the record")
    ap.add_argument("--probe_n", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--precond_every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--own_scale", type=float, default=None,
                    help="R10: factor on the optimizer's own second moment in the curvature (default: the batch size m from the minibatch identity; 1 = no correction)")
    ap.add_argument("--trace_diag", action="store_true",
                    help="R7-5: at every hyper-update also record tr v-hat, a probe's tr F and |gbar|^2, and the trace-implied noise scales (Adam only)")
    ap.add_argument("--out", default="probes/results/lm_marglik_closed_v4.jsonl")
    args = ap.parse_args()
    if args.curvature == "kron_free" and args.optimizer != "shampoo":
        raise SystemExit("kron_free needs --optimizer shampoo")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    R = args.context
    train, val, _, tok = load_lm_datasets(args.dataset, "./data", R)
    dgen = torch.Generator().manual_seed(1234)
    xs, ys = sample_windows(train.tokens, args.n_train, R, dgen)
    xs, ys = xs.to(dev), ys.to(dev)
    N = args.n_train
    vgen = torch.Generator().manual_seed(999)
    xv, yv = sample_windows(val.tokens, 1024, R, vgen)
    xv, yv = xv.to(dev), yv.to(dev)

    def mean_loss(model, X, Y) -> float:
        with torch.no_grad():
            tot = 0.0
            for i in range(0, X.size(0), 256):
                lv = model(X[i : i + 256])
                tot += float(F.cross_entropy(lv.reshape(-1, lv.size(-1)), Y[i : i + 256].reshape(-1), reduction="sum"))
            return tot / (X.size(0) * R)

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    tgen = torch.Generator().manual_seed(30_000 + args.seed)  # --trace_diag draws only; training and probe streams unchanged
    model = build_model("tiny_transformer", tok.vocab_size, R, 4, 4, 256, 0.0).to(dev)
    model.train()
    names = [n for n, _ in model.named_parameters()]
    names2d = [n for n, p in model.named_parameters() if p.dim() == 2]
    shapes = {n: tuple(p.shape) for n, p in model.named_parameters() if p.dim() == 2}
    groups = sorted({group_of(n) for n in names})
    gid = {g: i for i, g in enumerate(groups)}
    param_group = [gid[group_of(n)] for n in names]
    if args.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, weight_decay=0.0)
    elif args.optimizer == "shampoo":
        opt = Shampoo(model.named_parameters(), args.lr, 0.9, args.beta2, 1e-8, 0.0, args.precond_every, 1e-6, dev)
    else:
        opt = Muon(model.named_parameters(), 0.9, args.beta2, 1e-8, 0.0)
    log_delta = torch.full((len(groups),), args.init_log_delta, dtype=torch.float64, device=dev)
    if args.curvature == "fixed":
        log_delta.fill_(args.fixed_log10_delta * math.log(10))
    active = args.curvature != "none"
    history = []
    t0 = time.time()
    scale = N * R * R
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N, (args.m,), generator=gen).to(dev)
        model.zero_grad(set_to_none=True)
        logits = model(xs[idx])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ys[idx].reshape(-1))
        if active:
            d = log_delta.exp().float()
            prior = sum((d[param_group[i]] / (2 * N * R)) * p.pow(2).sum() for i, p in enumerate(model.parameters()))
            (loss + prior).backward()
        else:
            loss.backward()
        if args.optimizer == "adam":
            opt.step()
        else:
            opt.step(args.lr)
        if step % args.update_every == 0:
            rec = {"step": step, "val_loss": mean_loss(model, xv, yv), "train_loss_full": mean_loss(model, xs, ys)}
            if active and step >= args.burnin and args.curvature != "fixed":
                params = {k: v.detach() for k, v in model.named_parameters()}
                bc2 = 1 - args.beta2**step
                if args.curvature in ("diag_probe", "kron_probe", "diag_mc", "kron_mc"):
                    diag_curv, kron = probe_sums(model, params, names, names2d, shapes, xs, ys, args.probe_n, gen, args.chunk, dev, args.curvature.startswith("kron"), sampled=args.curvature.endswith("_mc"))
                    kron = kron if args.curvature.startswith("kron") else None
                else:
                    if args.optimizer == "adam":
                        v = torch.cat([(opt.state[p]["exp_avg_sq"] / bc2).flatten() for p in model.parameters()])
                    else:
                        v = torch.cat([(opt.state[n]["v"] / bc2).flatten() for n, _ in model.named_parameters()])
                    diag_curv = (args.m if args.own_scale is None else args.own_scale) * v.double()
                    kron = {n: {"L": args.m * opt.state[n]["L"].double() / bc2, "R": args.m * opt.state[n]["R"].double() / bc2} for n in names2d} if args.curvature == "kron_free" else None
                obj = LaplaceObjective(model, groups, gid, scale, diag_curv, kron, dev)
                log_delta = hyper_update(obj, log_delta, args.hyper_steps, args.hyper_lr)
                rec.update({"log10_delta": (log_delta / math.log(10)).tolist(), "gamma_over_P": obj.gamma_over_P(log_delta), "logml": float(obj.logml(log_delta))})
                if args.trace_diag and args.optimizer == "adam":
                    tp = trace_probe(model, params, names, xs, ys, args.probe_n, tgen, args.chunk, dev)
                    tr_v = float(torch.cat([(opt.state[p]["exp_avg_sq"] / bc2).flatten() for p in model.parameters()]).double().sum())
                    t_target = tp["tr_F"] / args.m + (1 - 1 / args.m) * tp["sum_gbar_sq_unbiased"]
                    rec["trace"] = {**tp, "tr_v": tr_v, "tr_v_over_target": tr_v / t_target, "B_v_trace": implied_B_trace(args.m, tr_v, tp["tr_F"]),
                                    "B_probe_direct": direct_B(tp["tr_F"], tp["sum_gbar_sq_unbiased"])}
                print(f"{args.optimizer}/{args.curvature} step={step} val={rec['val_loss']:.4f} train={rec['train_loss_full']:.4f} log10 delta=" + " ".join(f"{g}:{v:+.2f}" for g, v in zip(groups, rec["log10_delta"])), flush=True)
            else:
                print(f"{args.optimizer}/{args.curvature} step={step} val={rec['val_loss']:.4f} train={rec['train_loss_full']:.4f}", flush=True)
            history.append(rec)
    out = {"optimizer": args.optimizer, "curvature": args.curvature, "tag": args.tag, "hyper_lr": args.hyper_lr, "hyper_steps": args.hyper_steps, "fixed_log10_delta": args.fixed_log10_delta, "N": N, "m": args.m, "own_scale": args.own_scale, "steps": args.steps, "groups": groups,
           "final_val_loss": mean_loss(model, xv, yv), "final_train_loss": mean_loss(model, xs, ys),
           "final_log10_delta": (log_delta / math.log(10)).tolist() if active else None, "history": history, "seconds": time.time() - t0}
    with open(args.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(f"RESULT {args.optimizer}/{args.curvature} N={N} m={args.m} final val={out['final_val_loss']:.4f} train={out['final_train_loss']:.4f} "
          + (("log10 delta " + " ".join(f"{g}:{v:+.2f}" for g, v in zip(groups, out["final_log10_delta"]))) if active else ""), flush=True)


if __name__ == "__main__":
    main()
