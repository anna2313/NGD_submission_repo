"""S1b: is the large-m shape mismatch between Adam's v-hat and the predicted target probe noise or real?

Trains the byte-level tiny transformer on WikiText-103 exactly like the stationarity sweep
(AdamW, constant LR, random windows with replacement), then at the probe steps estimates the
predicted target  t = F/m + (1 - 1/m) * (n*gbar^2 - F)/(n - 1)  from two disjoint halves A, B
of n in probe_sizes sequences each.  Reports cos(v, t_A), cos(v, t_B), cos(t_A, t_B) and the
attenuation-corrected cosine  cos(v, t) / sqrt(cos(t_A, t_B)),  which extrapolates to an
infinitely large probe if the residual is independent estimator noise.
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

REPO = Path(__file__).resolve().parents[1] if (Path(__file__).resolve().parents[1] / "language_model_experiments").exists() else Path.cwd()
sys.path.insert(0, str(REPO))
from language_model_experiments.data import load_lm_datasets  # noqa: E402
from language_model_experiments.models import build_model  # noqa: E402

GROUPS = ("token_emb", "pos_emb", "attention", "mlp", "layernorm", "lm_head")


def group_of(name: str) -> str:
    if name.startswith("token_embedding"):
        return "token_emb"
    if name.startswith("position_embedding"):
        return "pos_emb"
    if name.startswith("lm_head"):
        return "lm_head"
    if "norm" in name:
        return "layernorm"
    if "self_attn" in name:
        return "attention"
    if "linear" in name:
        return "mlp"
    return "other"


def sample_windows(tokens: torch.Tensor, n: int, length: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, tokens.numel() - length - 1, (n,), generator=gen)
    idx = starts.unsqueeze(1) + torch.arange(length + 1).unsqueeze(0)
    seq = tokens[idx]
    return seq[:, :-1], seq[:, 1:]


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.double(), b.double(), dim=0))


def target_from_sums(sum_g: torch.Tensor, sum_g2: torch.Tensor, n: int, m: int) -> tuple[torch.Tensor, torch.Tensor]:
    fisher = sum_g2 / n
    gbar = sum_g / n
    cross = (n * gbar.pow(2) - fisher) / (n - 1)  # unbiased estimate of gbar^2 (same formula as the runner)
    alpha = 1.0 / m
    return alpha * fisher + (1.0 - alpha) * cross, fisher


def b_noise(t: torch.Tensor, f: torch.Tensor, m: int) -> float:
    """Gradient noise scale (McCandlish et al. 2018, B_simple) implied by the unbiased probe: tr(F - gbar^2) / tr(gbar^2)."""
    gsq = (t - f / m) / (1 - 1 / m)
    return float((f - gsq).sum() / gsq.sum().clamp_min(1e-30))


def probe(model, params, v_hat: torch.Tensor, slices: dict, tokens, R: int, m: int, sizes: list[int], gen, chunk: int, dev, return_vectors: bool = False) -> dict:
    names = list(params)

    def seq_loss(p, xs, ys):
        logits = functional_call(model, p, (xs.unsqueeze(0),))[0]
        return F.cross_entropy(logits, ys)

    per_seq = vmap(grad(seq_loss), in_dims=(None, 0, 0), chunk_size=chunk)
    n_max = max(sizes)
    numel = v_hat.numel()
    targets: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {"A": {}, "B": {}}
    pooled_sum_g = torch.zeros(numel, device=dev, dtype=torch.float64)
    pooled_sum_g2 = torch.zeros(numel, device=dev, dtype=torch.float64)
    for half in ("A", "B"):
        sum_g = torch.zeros(numel, device=dev, dtype=torch.float64)
        sum_g2 = torch.zeros(numel, device=dev, dtype=torch.float64)
        done = 0
        for size in sizes:
            x, y = sample_windows(tokens, size - done, R, gen)
            x, y = x.to(dev), y.to(dev)
            for i in range(0, x.size(0), chunk):
                g = per_seq(params, x[i : i + chunk], y[i : i + chunk])
                flat = torch.cat([g[k].reshape(g[k].size(0), -1) for k in names], dim=1).double()
                sum_g += flat.sum(0)
                sum_g2 += flat.pow(2).sum(0)
            done = size
            targets[half][size] = target_from_sums(sum_g, sum_g2, size, m)
        pooled_sum_g += sum_g
        pooled_sum_g2 += sum_g2
    out: dict = {"sizes": {}}
    v = v_hat.double()
    for size in sizes:
        t_a, f_a = targets["A"][size]
        t_b, f_b = targets["B"][size]
        c_va, c_vb, c_ab = cos(v, t_a), cos(v, t_b), cos(t_a, t_b)
        rec = {
            "cos_v_tA": c_va, "cos_v_tB": c_vb, "cos_tA_tB": c_ab,
            "cos_corrected": 0.5 * (c_va + c_vb) / math.sqrt(max(c_ab, 1e-12)),
            "cos_v_F": 0.5 * (cos(v, f_a) + cos(v, f_b)), "cos_FA_FB": cos(f_a, f_b),
            "log10_v_over_t": math.log10(float(v.norm()) / float(0.5 * (t_a.norm() + t_b.norm()))),
            "log10_vm_over_F": math.log10(float(v.norm()) * m / float(0.5 * (f_a.norm() + f_b.norm()))),
            "signal_share": float((t_a - f_a / m).norm() / t_a.norm()),
            "b_noise": b_noise(t_a, f_a, m),
            "groups": {},
        }
        for gname, sl in slices.items():
            ca, cb, cab = cos(v[sl], t_a[sl]), cos(v[sl], t_b[sl]), cos(t_a[sl], t_b[sl])
            rec["groups"][gname] = {"cos_v_t": 0.5 * (ca + cb), "cos_tA_tB": cab, "cos_corrected": 0.5 * (ca + cb) / math.sqrt(max(cab, 1e-12)),
                                    "log10_v_over_t": math.log10(float(v[sl].norm()) / float(0.5 * (t_a[sl].norm() + t_b[sl].norm()))),
                                    "log10_vm_over_F": math.log10(float(v[sl].norm()) * m / float(0.5 * (f_a[sl].norm() + f_b[sl].norm()))),
                                    "signal_share": float((t_a[sl] - f_a[sl] / m).norm() / t_a[sl].norm()),
                                    "b_noise": b_noise(t_a[sl], f_a[sl], m)}
        out["sizes"][size] = rec
    t_pool, f_pool = target_from_sums(pooled_sum_g, pooled_sum_g2, 2 * n_max, m)
    out["pooled"] = {"n": 2 * n_max, "cos_v_t": cos(v, t_pool), "cos_v_F": cos(v, f_pool),
                     "log10_v_over_t": math.log10(float(v.norm() / t_pool.norm())), "log10_vm_over_F": math.log10(float(v.norm() * m / f_pool.norm()))}
    if return_vectors:
        out["vectors"] = (t_pool, f_pool)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wikitext103")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--batches", type=int, nargs="+", default=[512, 1024])
    ap.add_argument("--beta2s", type=float, nargs="+", default=[0.999, 0.95])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--probe_steps", type=int, nargs="+", default=[2000, 4000])
    ap.add_argument("--probe_sizes", type=int, nargs="+", default=[128, 512, 2048, 8192])
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="probes/results/lm_probe_size.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    R = args.context
    train, val, _, tok = load_lm_datasets(args.dataset, "./data", R)
    tokens = train.tokens
    for m in args.batches:
        for b2 in args.beta2s:
            torch.manual_seed(args.seed)
            gen = torch.Generator().manual_seed(args.seed)
            model = build_model("tiny_transformer", tok.vocab_size, R, 4, 4, 256, 0.0).to(dev)
            model.train()  # non-fused attention path for vmap; dropout is 0
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, b2), eps=1e-8, weight_decay=args.weight_decay)
            names = [n for n, _ in model.named_parameters()]
            slices, off = {}, 0
            for n, p in model.named_parameters():
                g = group_of(n)
                slices.setdefault(g, [])
                slices[g].append(slice(off, off + p.numel()))
                off += p.numel()
            idx_of = {g: torch.cat([torch.arange(s.start, s.stop) for s in sl]).to(dev) for g, sl in slices.items()}
            t0 = time.time()
            for step in range(1, args.steps + 1):
                x, y = sample_windows(tokens, m, R, gen)
                opt.zero_grad(set_to_none=True)
                logits = model(x.to(dev))
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.to(dev).reshape(-1))
                loss.backward()
                opt.step()
                if step % 500 == 0:
                    print(f"m={m} beta2={b2} step={step} loss={loss.item():.3f} t={time.time() - t0:.0f}s", flush=True)
                if step in args.probe_steps:
                    params = {k: v.detach() for k, v in model.named_parameters()}
                    v_hat = torch.cat([(opt.state[p]["exp_avg_sq"] / (1 - b2**step)).flatten() for p in model.parameters()])
                    with torch.no_grad():
                        xv, yv = sample_windows(val.tokens, 512, R, gen)
                        lv = model(xv.to(dev))
                        val_loss = float(F.cross_entropy(lv.reshape(-1, lv.size(-1)), yv.to(dev).reshape(-1)))
                    res = probe(model, params, v_hat, idx_of, tokens, R, m, args.probe_sizes, gen, args.chunk, dev)
                    rec = {"m": m, "beta2": b2, "step": step, "val_loss": val_loss, "seed": args.seed, "seconds": time.time() - t0, **res}
                    with open(args.out, "a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    big = res["sizes"][max(args.probe_sizes)]
                    print(f"PROBE m={m} beta2={b2} step={step} val={val_loss:.3f} "
                          + " ".join(f"n={n}:cos={r['cos_v_tA']:.2f}/ab={r['cos_tA_tB']:.2f}/corr={r['cos_corrected']:.2f}" for n, r in res["sizes"].items())
                          + f" pooled={res['pooled']['cos_v_t']:.2f} log10(v/t)={big['log10_v_over_t']:+.2f} log10(vm/F)={big['log10_vm_over_F']:+.2f}", flush=True)
            del model, opt
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
