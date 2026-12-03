"""S2: does Adam's v-hat match the single-iterate target once the learning rate has decayed to zero?

Same training as S1b (AdamW, WT103, ctx 128), with --schedule constant or cosine (decay to 0 over the last
--decay_steps). At the end: split-half target probe (as in S1b), plus rank agreement between v-hat and the probe
Fisher F (Spearman, top-1 % overlap) as a proxy for "is v-hat a usable Fisher at the end of training".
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
from lm_probe_size import group_of, probe, sample_windows  # noqa: E402


def lr_at(step: int, total: int, schedule: str, decay_steps: int, lr: float, warmup_steps: int = 0) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return lr * step / warmup_steps
    start = total - decay_steps
    if schedule == "constant" or step <= start:
        return lr
    frac = (step - start) / decay_steps
    if schedule == "cosine":
        return lr * 0.5 * (1 + math.cos(math.pi * frac))
    if schedule == "linear":
        return lr * (1 - frac)
    raise ValueError(schedule)


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra = a.argsort().argsort().double()
    rb = b.argsort().argsort().double()
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])


def topk_overlap(a: torch.Tensor, b: torch.Tensor, frac: float = 0.01) -> float:
    k = max(1, int(frac * a.numel()))
    ia = set(a.topk(k).indices.tolist())
    ib = set(b.topk(k).indices.tolist())
    return len(ia & ib) / k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wikitext103")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--batches", type=int, nargs="+", default=[512])
    ap.add_argument("--beta2s", type=float, nargs="+", default=[0.999, 0.95])
    ap.add_argument("--schedules", nargs="+", default=["cosine", "constant"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--decay_steps", type=int, default=1000)
    ap.add_argument("--probe_sizes", type=int, nargs="+", default=[2048, 8192])
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="probes/results/lm_lr_decay.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    R = args.context
    train, val, _, tok = load_lm_datasets(args.dataset, "./data", R)
    tokens = train.tokens
    for m in args.batches:
        for b2 in args.beta2s:
            for schedule in args.schedules:
                torch.manual_seed(args.seed)
                gen = torch.Generator().manual_seed(args.seed)
                model = build_model("tiny_transformer", tok.vocab_size, R, 4, 4, 256, 0.0).to(dev)
                model.train()
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, b2), eps=1e-8, weight_decay=args.weight_decay)
                slices, off = {}, 0
                for n, p in model.named_parameters():
                    slices.setdefault(group_of(n), []).append(slice(off, off + p.numel()))
                    off += p.numel()
                idx_of = {g: torch.cat([torch.arange(s.start, s.stop) for s in sl]).to(dev) for g, sl in slices.items()}
                t0 = time.time()
                for step in range(1, args.steps + 1):
                    for grp in opt.param_groups:
                        grp["lr"] = lr_at(step, args.steps, schedule, args.decay_steps, args.lr)
                    x, y = sample_windows(tokens, m, R, gen)
                    opt.zero_grad(set_to_none=True)
                    logits = model(x.to(dev))
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.to(dev).reshape(-1))
                    loss.backward()
                    opt.step()
                    if step % 500 == 0:
                        print(f"m={m} beta2={b2} {schedule} step={step} lr={opt.param_groups[0]['lr']:.2e} loss={loss.item():.3f} t={time.time() - t0:.0f}s", flush=True)
                params = {k: v.detach() for k, v in model.named_parameters()}
                v_hat = torch.cat([(opt.state[p]["exp_avg_sq"] / (1 - b2**args.steps)).flatten() for p in model.parameters()])
                with torch.no_grad():
                    xv, yv = sample_windows(val.tokens, 512, R, gen)
                    lv = model(xv.to(dev))
                    val_loss = float(F.cross_entropy(lv.reshape(-1, lv.size(-1)), yv.to(dev).reshape(-1)))
                res = probe(model, params, v_hat, idx_of, tokens, R, m, args.probe_sizes, gen, args.chunk, dev, return_vectors=True)
                t_pool, f_pool = res.pop("vectors")
                v = v_hat.double()
                rank = {"spearman_v_F": spearman(v, f_pool), "spearman_v_t": spearman(v, t_pool), "top1pct_overlap_v_F": topk_overlap(v, f_pool),
                        "top1pct_overlap_v_t": topk_overlap(v, t_pool), "spearman_F_t": spearman(f_pool, t_pool)}
                rec = {"m": m, "beta2": b2, "schedule": schedule, "decay_steps": args.decay_steps, "steps": args.steps, "val_loss": val_loss,
                       "seed": args.seed, "seconds": time.time() - t0, "rank": rank, **res}
                with open(args.out, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                big = res["sizes"][max(args.probe_sizes)]
                print(f"RESULT m={m} beta2={b2} {schedule} val={val_loss:.3f} corr={big['cos_corrected']:.2f} ab={big['cos_tA_tB']:.2f} "
                      f"cos_v_F={big['cos_v_F']:.2f} log10(v/t)={big['log10_v_over_t']:+.2f} log10(vm/F)={big['log10_vm_over_F']:+.2f} "
                      f"sig={big['signal_share']:.2f} B={big['b_noise']:.0f} spearman(v,F)={rank['spearman_v_F']:.3f} top1%(v,F)={rank['top1pct_overlap_v_F']:.2f} "
                      f"spearman(v,t)={rank['spearman_v_t']:.3f}", flush=True)
                del model, opt
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
