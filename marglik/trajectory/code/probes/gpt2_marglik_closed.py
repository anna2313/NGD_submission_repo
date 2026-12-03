"""G1: closed-loop online marginal likelihood on GPT-2 small fine-tuned on a small WikiText-103 subset.

Prior: Gaussian centred at the pretrained weights (or at zero), one precision delta_g per parameter group, entering the
training loss as delta_g/(2 N R) ||theta_g - theta0_g||^2 (sum-over-tokens units, matching the curvature N R^2 F).
Every `update_every` steps after burn-in: diagonal Laplace at the current weights with curvature N R^2 F from a
per-sequence probe (diag_probe) or N R^2 m v-hat from Adam (diag_free), 50 warm-started Adam steps on log delta_g.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lm_marglik_closed_v4 import hyper_update  # noqa: E402
from lm_optimizers_compare import Muon  # noqa: E402
from lm_shampoo_probe import Shampoo  # noqa: E402
from probe_utils import per_example_sq_grads, train_step  # noqa: E402


def group_of(name: str) -> str:
    if "wte" in name:
        return "token_emb"
    if "wpe" in name:
        return "pos_emb"
    if ".attn." in name:
        return "attention"
    if ".mlp." in name:
        return "mlp"
    return "layernorm"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=2048)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--curvature", default="diag_free", choices=["none", "fixed", "diag_free", "diag_probe", "adamw_free", "adamw_probe", "adamw_fixed"])
    ap.add_argument("--fixed_lambda", type=float, default=None, help="with --curvature adamw_fixed: decoupled decay toward the prior centre")
    ap.add_argument("--init_lambda", type=float, default=1.0)
    ap.add_argument("--fixed_log10_delta", type=float, default=None)
    ap.add_argument("--prior_center", default="init", choices=["init", "zero"])
    ap.add_argument("--optimizer", default="adam", choices=["adam", "shampoo", "muon"], help="shampoo/muon act on the 2-D block matrices (AdamW elsewhere); only with the adamw_* arms")
    ap.add_argument("--precond_every", type=int, default=20)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--burnin", type=int, default=250)
    ap.add_argument("--update_every", type=int, default=250)
    ap.add_argument("--hyper_steps", type=int, default=50)
    ap.add_argument("--hyper_lr", type=float, default=0.1)
    ap.add_argument("--init_log10_delta", type=float, default=2.0)
    ap.add_argument("--probe_n", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--own_scale", type=float, default=None, help="R10: factor on v-hat in the diag_free curvature (default m; 1 = no batch-size correction)")
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--text_chars", type=int, default=30_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe_gen", default="train", choices=["train", "separate"],
                    help="generator for Fisher-probe draws: 'train' (original runs) or a separate one, so probing does not shift the training stream")
    ap.add_argument("--out", default="probes/results/gpt2_marglik_closed.jsonl")
    args = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    ids = torch.tensor(tok(Path("data/wikitext-103-raw/wiki.train.raw").read_text()[: args.text_chars])["input_ids"])
    vids = torch.tensor(tok(Path("data/wikitext-103-raw/wiki.valid.raw").read_text())["input_ids"])
    L = args.length
    R = L
    N = args.n_train
    dgen = torch.Generator().manual_seed(1234)
    st_tr = torch.randint(0, ids.numel() - L - 1, (N,), generator=dgen)
    xs = torch.stack([ids[s : s + L] for s in st_tr]); ys = torch.stack([ids[s + 1 : s + L + 1] for s in st_tr])
    vgen = torch.Generator().manual_seed(999)
    vst = torch.randint(0, vids.numel() - L - 1, (256,), generator=vgen)
    xv = torch.stack([vids[s : s + L] for s in vst]); yv = torch.stack([vids[s + 1 : s + L + 1] for s in vst])

    def mean_loss(model, X, Y, bs=16) -> float:
        model.eval()
        with torch.no_grad():
            tot = 0.0
            for i in range(0, X.size(0), bs):
                lg = model(X[i : i + bs].to(dev)).logits
                tot += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), Y[i : i + bs].to(dev).reshape(-1), reduction="sum"))
        model.train()
        return tot / (X.size(0) * L)

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    pgen = gen if args.probe_gen == "train" else torch.Generator().manual_seed(10_000 + args.seed)
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(dev)
    model.train()
    named = [(n, p) for n, p in model.named_parameters()]
    names = [n for n, _ in named]
    theta0 = [p.detach().clone() if args.prior_center == "init" else torch.zeros_like(p) for _, p in named]
    groups = sorted({group_of(n) for n in names})
    gid = {g: i for i, g in enumerate(groups)}
    param_group = [gid[group_of(n)] for n in names]
    is_block_mat = lambda n, p: p.dim() == 2 and n.startswith("transformer.h.")  # noqa: E731
    if args.optimizer == "adam":
        opt = torch.optim.Adam([p for _, p in named], lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, weight_decay=0.0)
        opt2 = None
    else:
        if not args.curvature.startswith("adamw"):
            raise SystemExit("shampoo/muon only with the decoupled (adamw_*) arms")
        blk = [(n, p) for n, p in named if is_block_mat(n, p)]
        rest = [p for n, p in named if not is_block_mat(n, p)]
        if args.optimizer == "shampoo":
            opt2 = Shampoo(blk, args.lr, 0.9, args.beta2, 1e-8, 0.0, args.precond_every, 1e-6, dev)
            for st in opt2.state.values():
                st["Lp"], st["Rp"] = st["Lp"].float(), st["Rp"].float()
        else:
            opt2 = Muon(blk, 0.9, args.beta2, 1e-8, 0.0)
        opt = torch.optim.Adam(rest, lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, weight_decay=0.0)
    log_delta = torch.full((len(groups),), args.init_log10_delta * math.log(10), dtype=torch.float64, device=dev)
    if args.curvature == "fixed":
        log_delta.fill_(args.fixed_log10_delta * math.log(10))
    active = args.curvature != "none"
    decoupled = args.curvature.startswith("adamw")
    lam_vec = [args.fixed_lambda if args.curvature == "adamw_fixed" else args.init_lambda] * len(groups) if decoupled else None
    log_lam = torch.tensor([math.log(x) for x in lam_vec], dtype=torch.float64, device=dev) if decoupled else None
    print(f"groups {groups}; P per group " + " ".join(f"{g}:{sum(p.numel() for n, p in named if group_of(n) == g)}" for g in groups), flush=True)

    slices = []  # (group, offset, numel) per parameter: group sums as slice reductions, never a 124M-element gather/scatter
    off = 0
    for i, (_, p) in enumerate(named):
        slices.append((param_group[i], off, p.numel()))
        off += p.numel()
    P_g = torch.tensor([sum(n for g, _, n in slices if g == k) for k in range(len(groups))], dtype=torch.float64, device=dev)

    class DiagObjective:
        """Diagonal Laplace evidence for per-group delta with the prior centred at theta0 (||theta - theta0||^2 per group)."""

        def __init__(self, H: torch.Tensor):
            self.H = H.float().clamp_min(0)  # float32: 124M-dim pieces, group sums in float64
            self.th2 = torch.zeros(len(groups), dtype=torch.float64, device=dev)
            for i, ((_, p), t0) in enumerate(zip(named, theta0)):
                self.th2[param_group[i]] += float((p.detach() - t0).double().pow(2).sum())
            self.P = P_g

        def logml(self, log_delta: torch.Tensor) -> torch.Tensor:
            d = log_delta.exp()
            val = (-0.5 * d * self.th2 + 0.5 * self.P * log_delta).sum()
            for g, o, n in slices:
                val = val - 0.5 * (self.H[o : o + n] + d[g].float()).log().sum().double()
            return val

        def gamma_over_P(self, log_delta: torch.Tensor) -> list[float]:
            d = log_delta.exp().float()
            gam = torch.zeros(len(groups), dtype=torch.float64, device=dev)
            for g, o, n in slices:
                h = self.H[o : o + n]
                gam[g] += float((h / (h + d[g])).sum())
            return (gam / self.P).tolist()

    def probe_diag(n_probe: int) -> torch.Tensor:
        # Clears ALL model gradients per example (repair of review finding 1: opt.zero_grad missed opt2's matrices).
        idx = torch.randint(0, N, (n_probe,), generator=pgen).tolist()
        losses = [(lambda i=i: F.cross_entropy(model(xs[i : i + 1].to(dev)).logits[0], ys[i].to(dev))) for i in idx]
        return per_example_sq_grads(model, [p for _, p in named], losses)

    history = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N, (args.m,), generator=gen)

        def loss_fn() -> torch.Tensor:
            lg = model(xs[idx].to(dev)).logits
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), ys[idx].to(dev).reshape(-1))
            if active and not decoupled:
                d = log_delta.exp().float()
                loss = loss + sum((d[param_group[i]] / (2 * N * R)) * (p - theta0[i]).pow(2).sum() for i, (_, p) in enumerate(named))
            return loss

        # train_step clears ALL model gradients before backward (repair of review finding 1).
        train_step(model, loss_fn, [opt.step] + ([lambda: opt2.step(args.lr)] if opt2 is not None else []))
        if decoupled:
            with torch.no_grad():
                for i, (_, p) in enumerate(named):
                    p.sub_(p - theta0[i], alpha=args.lr * lam_vec[param_group[i]])
        if step % args.update_every == 0:
            rec = {"step": step, "val_loss": mean_loss(model, xv, yv), "train_loss_full": mean_loss(model, xs, ys), "seconds": time.time() - t0}
            if active and step >= args.burnin and args.curvature in ("adamw_free", "adamw_probe"):
                bc2 = 1 - args.beta2**step
                v = torch.cat([((opt2.state[n]["v"] if (opt2 is not None and n in opt2.state) else opt.state[p]["exp_avg_sq"]) / bc2).flatten() for n, p in named])  # float32
                H = float(N * R * R) * (probe_diag(args.probe_n).float() if args.curvature == "adamw_probe" else args.m * v)
                c = N * R * (v.sqrt() + 1e-8)
                del v
                th2c = torch.zeros(len(groups), dtype=torch.float64, device=dev)
                P = P_g
                for i, ((_, p), t0_) in enumerate(zip(named, theta0)):
                    g, o, n = slices[i]
                    th2c[g] += float((c[o : o + n] * (p.detach() - t0_).flatten().pow(2)).double().sum())
                ll = log_lam.clone().requires_grad_(True)
                hopt = torch.optim.Adam([ll], lr=args.hyper_lr)
                for _ in range(args.hyper_steps):
                    hopt.zero_grad()
                    lam = ll.exp()
                    val = (-0.5 * lam * th2c + 0.5 * P * ll).sum()
                    for g, o, n in slices:
                        val = val - 0.5 * (H[o : o + n] + lam[g].float() * c[o : o + n]).log().sum().double()
                    (-val).backward()
                    hopt.step()
                log_lam = ll.detach()
                lam_vec = [float(x) for x in log_lam.exp().tolist()]
                gam = torch.zeros(len(groups), dtype=torch.float64, device=dev)
                lsum = torch.zeros(len(groups), dtype=torch.float64, device=dev)
                for g, o, n in slices:
                    Lam = lam_vec[g] * c[o : o + n]
                    gam[g] += float((H[o : o + n] / (H[o : o + n] + Lam)).sum())
                    lsum[g] += float(Lam.log10().sum())
                rec.update({"log10_lambda": (log_lam / math.log(10)).tolist(), "implied_log10_delta": (lsum / P).tolist(), "gamma_over_P": (gam / P).tolist()})
                del H, c, th2c, gam, lsum
                torch.cuda.empty_cache()
                print(f"{args.curvature} step={step} val={rec['val_loss']:.4f} train={rec['train_loss_full']:.4f} log10 lambda=" + " ".join(f"{g}:{x:+.2f}" for g, x in zip(groups, rec["log10_lambda"])) + " | implied log10 delta=" + " ".join(f"{x:+.2f}" for x in rec["implied_log10_delta"]) + f" t={rec['seconds']:.0f}s", flush=True)
            elif active and step >= args.burnin and args.curvature in ("diag_free", "diag_probe"):
                bc2 = 1 - args.beta2**step
                if args.curvature == "diag_probe":
                    diag_curv = probe_diag(args.probe_n).float()
                else:
                    diag_curv = (args.m if args.own_scale is None else args.own_scale) * torch.cat([(opt.state[p]["exp_avg_sq"] / bc2).flatten() for _, p in named])
                obj = DiagObjective(float(N * R * R) * diag_curv)
                log_delta = hyper_update(obj, log_delta, args.hyper_steps, args.hyper_lr)
                rec.update({"log10_delta": (log_delta / math.log(10)).tolist(), "gamma_over_P": obj.gamma_over_P(log_delta), "logml": float(obj.logml(log_delta))})
                del obj, diag_curv
                torch.cuda.empty_cache()
                print(f"{args.curvature} step={step} val={rec['val_loss']:.4f} train={rec['train_loss_full']:.4f} log10 delta=" + " ".join(f"{g}:{v:+.2f}" for g, v in zip(groups, rec["log10_delta"])) + f" t={rec['seconds']:.0f}s", flush=True)
            else:
                print(f"{args.curvature} step={step} val={rec['val_loss']:.4f} train={rec['train_loss_full']:.4f} t={rec['seconds']:.0f}s", flush=True)
            history.append(rec)
    out = {"model": "gpt2", "optimizer": args.optimizer, "curvature": args.curvature, "prior_center": args.prior_center, "fixed_log10_delta": args.fixed_log10_delta, "fixed_lambda": args.fixed_lambda, "final_log10_lambda": (log_lam / math.log(10)).tolist() if decoupled else None, "N": N, "m": args.m, "own_scale": args.own_scale, "steps": args.steps,
           "lr": args.lr, "beta2": args.beta2, "groups": groups, "seed": args.seed, "final_val_loss": mean_loss(model, xv, yv), "final_train_loss": mean_loss(model, xs, ys),
           "final_log10_delta": (log_delta / math.log(10)).tolist() if (active and not decoupled) else None, "history": history, "seconds": time.time() - t0}
    with open(args.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(f"RESULT {args.curvature} N={N} m={args.m} final val={out['final_val_loss']:.4f} train={out['final_train_loss']:.4f} " + (("log10 delta " + " ".join(f"{g}:{v:+.2f}" for g, v in zip(groups, out["final_log10_delta"]))) if out["final_log10_delta"] else "") + (("log10 lambda " + " ".join(f"{g}:{v:+.2f}" for g, v in zip(groups, out["final_log10_lambda"]))) if out["final_log10_lambda"] else ""), flush=True)


if __name__ == "__main__":
    main()
