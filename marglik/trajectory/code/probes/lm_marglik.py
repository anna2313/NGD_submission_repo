"""T6a: online marginal likelihood with Adam's v-hat as the curvature (WikiText-103 byte-level Transformer).

At checkpoints during training (constant LR or cosine decay to zero) we compute a probe Fisher F (per-sequence eFIM
diagonal), gbar^2 and the noise scale B, and compare the prior precision chosen by a diagonal Laplace marginal
likelihood with curvature N F (reference) against curvature N m v-hat ("Fisher for free"), with two update rules:
(1) MacKay fixed point delta = gamma / |theta|^2, (2) 50 Adam steps on log delta. Also per parameter group.
Open loop: the hyperparameters are not fed back into training, so the question is purely whether v-hat is a reliable
curvature at that point. Likelihood convention: one sequence = sum over its 128 token losses, N = training sequences.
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
from lm_lr_decay import lr_at  # noqa: E402
from lm_probe_size import cos, group_of, sample_windows  # noqa: E402
from noise_scale_utils import direct_B, implied_B_trace  # noqa: E402


def grad_sums(model, params, names, tokens, R, n, gen, chunk, dev):
    def seq_loss(p, xs, ys):
        return F.cross_entropy(functional_call(model, p, (xs.unsqueeze(0),))[0], ys)

    per_seq = vmap(grad(seq_loss), in_dims=(None, 0, 0), chunk_size=chunk)
    numel = sum(p.numel() for p in params.values())
    sum_g = torch.zeros(numel, device=dev, dtype=torch.float64)
    sum_g2 = torch.zeros(numel, device=dev, dtype=torch.float64)
    x, y = sample_windows(tokens, n, R, gen)
    x, y = x.to(dev), y.to(dev)
    for i in range(0, n, chunk):
        g = per_seq(params, x[i : i + chunk], y[i : i + chunk])
        flat = torch.cat([g[k].reshape(g[k].size(0), -1) for k in names], 1).double()
        sum_g += flat.sum(0)
        sum_g2 += flat.pow(2).sum(0)
    return sum_g, sum_g2


def laplace_delta(H: torch.Tensor, theta: torch.Tensor, groups: dict | None = None, iters: int = 30, adam_steps: int = 50, init_log_delta: float | None = None) -> dict:
    """H = curvature without the prior (N F or N m v). Global delta by fixed point and by Adam; per-group fixed point."""
    H = H.double().clamp_min(0)
    th2 = float(theta.pow(2).sum())
    P = H.numel()
    delta = 1.0
    for _ in range(iters):
        gamma = float((H / (H + delta)).sum())
        delta = gamma / th2
    gamma = float((H / (H + delta)).sum())

    def logml(ld: torch.Tensor) -> torch.Tensor:
        d = ld.exp()
        return -0.5 * d * th2 + 0.5 * P * ld - 0.5 * (H + d).log().sum()

    ld = torch.tensor(0.0 if init_log_delta is None else init_log_delta, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([ld], lr=0.1)
    for _ in range(adam_steps if init_log_delta is not None else 300):
        opt.zero_grad()
        (-logml(ld)).backward()
        opt.step()
    out = {"fixed_point": {"delta": delta, "gamma": gamma}, "adam": {"delta": float(ld.exp()), "gamma": float((H / (H + ld.exp())).sum())},
           "logml_at_fixed": float(logml(torch.tensor(math.log(delta), dtype=torch.float64)))}
    if groups:
        per = {}
        for g, ix in groups.items():
            Hg, tg = H[ix], theta[ix]
            d = 1.0
            for _ in range(iters):
                d = float((Hg / (Hg + d)).sum()) / float(tg.pow(2).sum())
            per[g] = d
        out["per_group_fixed_point"] = per
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wikitext103")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--batches", type=int, nargs="+", default=[32, 512])
    ap.add_argument("--beta2s", type=float, nargs="+", default=[0.999, 0.95])
    ap.add_argument("--schedules", nargs="+", default=["constant", "cosine"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--decay_steps", type=int, default=1000)
    ap.add_argument("--warmup_steps", type=int, default=0)
    ap.add_argument("--ckpts", type=int, nargs="+", default=[500, 1000, 2000, 3000, 4000])
    ap.add_argument("--probe_n", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fixed_val", action="store_true", help="evaluate every checkpoint on one fixed set of 512 validation windows")
    ap.add_argument("--probe_gen", default="train", choices=["train", "separate"], help="generator for probe draws ('train' = original runs)")
    ap.add_argument("--refresh_K", type=int, default=0,
                    help="R6b: at each checkpoint also average |g_B|^2 over K fresh minibatches at the frozen weights (a history-free accumulator)")
    ap.add_argument("--probe_reps", type=int, default=1, help="R6b: independent repeats of the probe at each checkpoint (fixed-weight probe uncertainty)")
    ap.add_argument("--n_scales", type=int, nargs="+", default=[0, 65536, 4096, 512], help="dataset sizes N (sequences) for the Laplace; 0 = full training set")
    ap.add_argument("--out", default="probes/results/lm_marglik.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    R = args.context
    train, val, _, tok = load_lm_datasets(args.dataset, "./data", R)
    tokens = train.tokens
    N = tokens.numel() // R  # training sequences
    xv_fix, yv_fix = sample_windows(val.tokens, 512, R, torch.Generator().manual_seed(999)) if args.fixed_val else (None, None)
    for m in args.batches:
        for b2 in args.beta2s:
            for schedule in args.schedules:
                torch.manual_seed(args.seed)
                gen = torch.Generator().manual_seed(args.seed)
                pgen = gen if args.probe_gen == "train" else torch.Generator().manual_seed(10_000 + args.seed)
                rgen = torch.Generator().manual_seed(20_000 + args.seed)  # R6b draws only; leaves gen and pgen streams unchanged
                model = build_model("tiny_transformer", tok.vocab_size, R, args.n_layers, args.n_heads, args.d_model, 0.0).to(dev)
                model.train()
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, b2), eps=1e-8, weight_decay=args.weight_decay)
                names = [n for n, _ in model.named_parameters()]
                groups, off = {}, 0
                for n, p in model.named_parameters():
                    groups.setdefault(group_of(n), []).append(torch.arange(off, off + p.numel()))
                    off += p.numel()
                groups = {g: torch.cat(ix).to(dev) for g, ix in groups.items()}
                t0 = time.time()
                ckpts = []
                warm = {n: {"ref": None, "free": None} for n in args.n_scales}
                for step in range(1, args.steps + 1):
                    for grp in opt.param_groups:
                        grp["lr"] = lr_at(step, args.steps, schedule, args.decay_steps, args.lr, args.warmup_steps)
                    x, y = sample_windows(tokens, m, R, gen)
                    opt.zero_grad(set_to_none=True)
                    logits = model(x.to(dev))
                    F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.to(dev).reshape(-1)).backward()
                    opt.step()
                    if step in args.ckpts:
                        params = {k: v.detach() for k, v in model.named_parameters()}
                        sg, sg2 = grad_sums(model, params, names, tokens, R, args.probe_n, pgen, args.chunk, dev)
                        n = args.probe_n
                        fisher = sg2 / n  # eFIM of the per-sequence MEAN token loss
                        gsq = (n * (sg / n).pow(2) - fisher) / (n - 1)
                        B = float((fisher - gsq).sum() / gsq.sum().clamp_min(1e-30))
                        v = torch.cat([(opt.state[p]["exp_avg_sq"] / (1 - b2**step)).flatten() for p in model.parameters()]).double()
                        theta = torch.cat([p.detach().flatten() for p in model.parameters()]).double()
                        with torch.no_grad():
                            if args.fixed_val:
                                val_loss = sum(float(F.cross_entropy(model(xv_fix[i : i + 64].to(dev)).reshape(-1, tok.vocab_size), yv_fix[i : i + 64].to(dev).reshape(-1), reduction="sum"))
                                               for i in range(0, 512, 64)) / yv_fix.numel()
                            else:
                                xv, yv = sample_windows(val.tokens, 256, R, pgen)
                                lv = model(xv.to(dev))
                                val_loss = float(F.cross_entropy(lv.reshape(-1, lv.size(-1)), yv.to(dev).reshape(-1)))
                        th2 = float(theta.pow(2).sum())
                        P = theta.numel()
                        by_n = {}
                        for n_sc in args.n_scales:
                            Nn = N if n_sc == 0 else n_sc
                            scale = Nn * R * R  # sum-over-tokens likelihood per sequence: gradient = R * mean-loss gradient
                            ref = laplace_delta(scale * fisher, theta, groups, init_log_delta=warm[n_sc]["ref"])
                            free = laplace_delta(scale * m * v, theta, groups, init_log_delta=warm[n_sc]["free"])
                            warm[n_sc] = {"ref": math.log(ref["adam"]["delta"]), "free": math.log(free["adam"]["delta"])}
                            Hr = (scale * fisher).clamp_min(0)

                            def lml(d: float) -> float:
                                return float(-0.5 * d * th2 + 0.5 * P * math.log(d) - 0.5 * (Hr + d).log().sum())

                            by_n[str(Nn)] = {"N": Nn, "ref": ref, "free": free, "gamma_over_P_F": ref["fixed_point"]["gamma"] / P, "gamma_over_P_v": free["fixed_point"]["gamma"] / P,
                                             "log10_delta_ratio_fixed_point": math.log10(free["fixed_point"]["delta"] / ref["fixed_point"]["delta"]),
                                             "log10_delta_ratio_adam": math.log10(free["adam"]["delta"] / ref["adam"]["delta"]),
                                             "log10_gamma_ratio_fixed_point": math.log10(free["fixed_point"]["gamma"] / ref["fixed_point"]["gamma"]),
                                             "logml_gap_nats": lml(ref["fixed_point"]["delta"]) - lml(free["fixed_point"]["delta"]),
                                             "per_group_log10_delta_ratio": {g: math.log10(free["per_group_fixed_point"][g] / ref["per_group_fixed_point"][g]) for g in groups}}
                        r6 = {}
                        if args.refresh_K > 0:  # history-free accumulator at the same weights: mean of |g_B|^2 over fresh minibatches
                            trs = []
                            for _ in range(args.refresh_K):
                                xr, yr = sample_windows(tokens, m, R, rgen)
                                model.zero_grad(set_to_none=True)
                                lr_ = model(xr.to(dev))
                                F.cross_entropy(lr_.reshape(-1, lr_.size(-1)), yr.to(dev).reshape(-1)).backward()
                                trs.append(float(sum(p.grad.double().pow(2).sum() for p in model.parameters())))
                            model.zero_grad(set_to_none=True)
                            tr_fresh = sum(trs) / len(trs)
                            r6.update({"refresh_K": args.refresh_K, "tr_fresh": tr_fresh, "tr_fresh_se": float(torch.tensor(trs).std() / math.sqrt(len(trs))),
                                       "B_refresh_trace": implied_B_trace(m, tr_fresh, float(fisher.sum()))})
                        if args.probe_reps > 1:  # independent probes at the same weights
                            reps = [{"tr_F": float(fisher.sum()), "sum_gbar_sq_unbiased": float(gsq.sum())}]
                            for _ in range(args.probe_reps - 1):
                                sgr, sg2r = grad_sums(model, params, names, tokens, R, args.probe_n, rgen, args.chunk, dev)
                                fr = sg2r / n
                                reps.append({"tr_F": float(fr.sum()), "sum_gbar_sq_unbiased": float(((n * (sgr / n).pow(2) - fr) / (n - 1)).sum())})
                            for rr in reps:
                                rr["B_probe_direct"] = direct_B(rr["tr_F"], rr["sum_gbar_sq_unbiased"])
                                rr["B_v_trace"] = implied_B_trace(m, float(v.sum()), rr["tr_F"])
                                if "tr_fresh" in r6:
                                    rr["B_refresh_trace"] = implied_B_trace(m, r6["tr_fresh"], rr["tr_F"])
                            r6["probe_reps"] = reps
                        full = by_n[str(N)] if str(N) in by_n else next(iter(by_n.values()))
                        tr_v, tr_F, s_g = float(v.sum()), float(fisher.sum()), float(gsq.sum())
                        rec = {"m": m, "beta2": b2, "schedule": schedule, "warmup_steps": args.warmup_steps, "lr": args.lr, "step": step, "val_loss": val_loss, "B_probe": B, "m_over_B": m / B,
                               "seed": args.seed, "args": vars(args), "tr_v": tr_v, "tr_F": tr_F, "sum_gbar_sq_unbiased": s_g,
                               "B_v_trace": implied_B_trace(m, tr_v, tr_F), "B_probe_direct": direct_B(tr_F, s_g),
                               "cos_v_F": cos(v, fisher), "log10_vm_over_F": math.log10(float((m * v).norm() / fisher.norm())), "P": P, "N_full": N,
                               "by_N": by_n, "ref": full["ref"], "free": full["free"],
                               "log10_delta_ratio_fixed_point": full["log10_delta_ratio_fixed_point"], "log10_delta_ratio_adam": full["log10_delta_ratio_adam"],
                               "log10_gamma_ratio_fixed_point": full["log10_gamma_ratio_fixed_point"], "logml_gap_nats": full["logml_gap_nats"],
                               "per_group_log10_delta_ratio": full["per_group_log10_delta_ratio"], "seconds": time.time() - t0, **r6}
                        ckpts.append(rec)
                        with open(args.out, "a") as fh:
                            fh.write(json.dumps(rec) + "\n")
                        print(f"RESULT m={m} beta2={b2} {schedule} step={step} val={val_loss:.3f} B={B:.0f} m/B={m / B:.2f} cos(v,F)={rec['cos_v_F']:.2f} "
                              + " ".join(f"N={k}:d_ratio={d['log10_delta_ratio_fixed_point']:+.2f}/{d['log10_delta_ratio_adam']:+.2f},gamma/P={d['gamma_over_P_F']:.2f}" for k, d in by_n.items()), flush=True)
                del model, opt
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
