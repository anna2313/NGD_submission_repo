"""T6c: closed-loop online marginal likelihood with Adam's v-hat as the curvature (laplace-torch protocol).

Small training subset (N sequences) of WikiText-103 so that the prior matters. Plain Adam (no decoupled decay); the
prior enters the training objective as sum_g delta_g / (2 N) ||theta_g||^2 (one precision per parameter group), whose
gradient goes through Adam's preconditioner. Every `update_every` steps after `burnin`: fit a diagonal Laplace at the
current weights with curvature H = N R^2 F (sum-over-tokens convention) where F is either the per-sequence probe
empirical Fisher ("fisher") or m v-hat ("vhat"), then 50 warm-started Adam steps on log delta_g maximising the Laplace
log marginal likelihood, and continue training with the new delta_g. Arm "none": delta = 0 throughout.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parent if (HERE.parent / "language_model_experiments").exists() else Path.cwd()
sys.path.insert(0, str(REPO))
from language_model_experiments.data import load_lm_datasets  # noqa: E402
from language_model_experiments.models import build_model  # noqa: E402
from lm_probe_size import cos, group_of, sample_windows  # noqa: E402


def hyper_update(H: torch.Tensor, theta: torch.Tensor, gidx: torch.Tensor, n_groups: int, log_delta: torch.Tensor, steps: int, lr: float) -> tuple[torch.Tensor, dict]:
    """Maximise sum_g [ -delta_g/2 |theta_g|^2 + P_g/2 log delta_g ] - 1/2 sum_i log(H_i + delta_{g(i)}) over log delta."""
    H = H.double().clamp_min(0)
    th2_g = torch.zeros(n_groups, dtype=torch.float64, device=H.device).index_add_(0, gidx, theta.double().pow(2))
    P_g = torch.zeros(n_groups, dtype=torch.float64, device=H.device).index_add_(0, gidx, torch.ones_like(theta, dtype=torch.float64))
    ld = log_delta.clone().double().requires_grad_(True)
    opt = torch.optim.Adam([ld], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        d = ld.exp()
        lml = (-0.5 * d * th2_g + 0.5 * P_g * ld).sum() - 0.5 * (H + d[gidx]).log().sum()
        (-lml).backward()
        opt.step()
    with torch.no_grad():
        d = ld.exp()
        gamma_g = torch.zeros(n_groups, dtype=torch.float64, device=H.device).index_add_(0, gidx, H / (H + d[gidx]))
        lml = float((-0.5 * d * th2_g + 0.5 * P_g * ld).sum() - 0.5 * (H + d[gidx]).log().sum())
    return ld.detach(), {"gamma_over_P": (gamma_g / P_g).tolist(), "logml": lml}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wikitext103")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--n_train", type=int, default=8192, help="training subset size in sequences")
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--arms", nargs="+", default=["none", "fisher", "vhat"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--burnin", type=int, default=500)
    ap.add_argument("--update_every", type=int, default=500)
    ap.add_argument("--hyper_steps", type=int, default=50)
    ap.add_argument("--hyper_lr", type=float, default=0.1)
    ap.add_argument("--init_log_delta", type=float, default=0.0)
    ap.add_argument("--probe_n", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="probes/results/lm_marglik_closed.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    R = args.context
    train, val, _, tok = load_lm_datasets(args.dataset, "./data", R)
    dgen = torch.Generator().manual_seed(1234)
    xs, ys = sample_windows(train.tokens, args.n_train, R, dgen)  # fixed small training set
    xs, ys = xs.to(dev), ys.to(dev)
    N = args.n_train
    vgen = torch.Generator().manual_seed(999)
    xv, yv = sample_windows(val.tokens, 1024, R, vgen)
    xv, yv = xv.to(dev), yv.to(dev)

    def val_loss(model) -> float:
        with torch.no_grad():
            tot = 0.0
            for i in range(0, 1024, 256):
                lv = model(xv[i : i + 256])
                tot += float(F.cross_entropy(lv.reshape(-1, lv.size(-1)), yv[i : i + 256].reshape(-1), reduction="sum"))
            return tot / (1024 * R)

    def train_loss_full(model) -> float:
        with torch.no_grad():
            tot = 0.0
            for i in range(0, N, 256):
                lv = model(xs[i : i + 256])
                tot += float(F.cross_entropy(lv.reshape(-1, lv.size(-1)), ys[i : i + 256].reshape(-1), reduction="sum"))
            return tot / (N * R)

    for arm in args.arms:
        torch.manual_seed(args.seed)
        gen = torch.Generator().manual_seed(args.seed)
        model = build_model("tiny_transformer", tok.vocab_size, R, 4, 4, 256, 0.0).to(dev)
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, weight_decay=0.0)
        names = [n for n, _ in model.named_parameters()]
        groups = sorted({group_of(n) for n in names})
        gid = {g: i for i, g in enumerate(groups)}
        gidx = torch.cat([torch.full((p.numel(),), gid[group_of(n)], dtype=torch.long) for n, p in model.named_parameters()]).to(dev)
        param_group = [gid[group_of(n)] for n in names]
        log_delta = torch.full((len(groups),), args.init_log_delta, dtype=torch.float64, device=dev)
        active = arm != "none"
        history = []
        t0 = time.time()
        for step in range(1, args.steps + 1):
            idx = torch.randint(0, N, (args.m,), generator=gen).to(dev)
            opt.zero_grad(set_to_none=True)
            logits = model(xs[idx])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ys[idx].reshape(-1))
            if active:
                d = log_delta.exp().float()
                prior = sum((d[param_group[i]] / (2 * N)) * p.pow(2).sum() for i, p in enumerate(model.parameters()))
                (loss + prior).backward()
            else:
                loss.backward()
            opt.step()
            if active and step >= args.burnin and step % args.update_every == 0:
                params = {k: v.detach() for k, v in model.named_parameters()}
                theta = torch.cat([p.detach().flatten() for p in model.parameters()])
                if arm == "fisher":
                    sg, sg2 = probe_small(model, params, names, xs, ys, args.probe_n, gen, args.chunk, dev)
                    curv = sg2 / args.probe_n
                else:
                    curv = args.m * torch.cat([(opt.state[p]["exp_avg_sq"] / (1 - args.beta2**step)).flatten() for p in model.parameters()]).double()
                H = N * R * R * curv
                log_delta, info = hyper_update(H, theta, gidx, len(groups), log_delta, args.hyper_steps, args.hyper_lr)
                rec = {"step": step, "log10_delta": (log_delta / math.log(10)).tolist(), **info, "val_loss": val_loss(model), "train_loss_full": train_loss_full(model)}
                history.append(rec)
                print(f"{arm} step={step} val={rec['val_loss']:.4f} train={rec['train_loss_full']:.4f} log10 delta=" + " ".join(f"{g}:{v:+.2f}" for g, v in zip(groups, rec["log10_delta"])), flush=True)
            elif step % args.update_every == 0:
                rec = {"step": step, "val_loss": val_loss(model), "train_loss_full": train_loss_full(model)}
                history.append(rec)
                print(f"{arm} step={step} val={rec['val_loss']:.4f} train={rec['train_loss_full']:.4f}", flush=True)
        out = {"arm": arm, "N": N, "m": args.m, "steps": args.steps, "groups": groups, "final_val_loss": val_loss(model), "final_train_loss": train_loss_full(model),
               "final_log10_delta": (log_delta / math.log(10)).tolist() if active else None, "history": history, "seconds": time.time() - t0}
        with open(args.out, "a") as fh:
            fh.write(json.dumps(out) + "\n")
        print(f"RESULT arm={arm} N={N} m={args.m} final val={out['final_val_loss']:.4f} train={out['final_train_loss']:.4f} "
              + (("log10 delta " + " ".join(f"{g}:{v:+.2f}" for g, v in zip(groups, out["final_log10_delta"]))) if active else ""), flush=True)
        del model, opt
        torch.cuda.empty_cache()


def probe_small(model, params, names, xs, ys, n, gen, chunk, dev):
    """Per-sequence gradient sums on n sequences drawn from the small training set."""
    from torch.func import functional_call, grad, vmap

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
    return sum_g, sum_g2


if __name__ == "__main__":
    main()
