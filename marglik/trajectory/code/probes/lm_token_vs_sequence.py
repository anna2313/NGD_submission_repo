"""Tokens vs sequences: how much larger is the per-sequence squared gradient than the per-token one?

For a probe of S sequences of length R we compute per-token gradients g_{s,r} = grad of the
r-th token's cross-entropy and report, per parameter tensor,

    kappa = sum_s |sum_r g_{s,r}|^2 / sum_{s,r} |g_{s,r}|^2        in [~1, R]

with the true next tokens ("empirical Fisher") and with tokens sampled from the model's own
predictive given the data prefix ("MC Fisher"; cross terms vanish in expectation, so kappa
should be about 1). rho = (kappa - 1) / (R - 1) is the mean within-sequence correlation.
Adam's bias-corrected v after training at batch m is compared with the predicted target
built from the per-sequence (mean-loss) empirical Fisher.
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


def probe(model, params, x: torch.Tensor, y: torch.Tensor, chunk: int) -> dict:
    """Returns per-tensor sums: tok = sum_{s,r} g^2, seq = sum_s (sum_r g)^2, for true and sampled labels."""
    S, R = y.shape

    def token_loss(p, xs, ys, mask):
        # mask is a one-hot row selecting token r; indexing by a vmapped scalar is data-dependent
        logits = functional_call(model, p, (xs.unsqueeze(0),))[0]
        return (F.cross_entropy(logits, ys, reduction="none") * mask).sum()

    per_token = vmap(grad(token_loss), in_dims=(None, None, None, 0), chunk_size=chunk)
    with torch.no_grad():
        logits = functional_call(model, params, (x,))
        y_sampled = torch.distributions.Categorical(logits=logits).sample()
    sums = {lab: {k: {"tok": torch.zeros_like(v), "seq": torch.zeros_like(v)} for k, v in params.items()} for lab in ("true", "sampled")}
    rs = torch.eye(R, device=x.device)
    for s in range(S):
        for lab, ys in (("true", y[s]), ("sampled", y_sampled[s])):
            g = per_token(params, x[s], ys, rs)  # dict of [R, ...]
            for k in params:
                sums[lab][k]["tok"] += g[k].pow(2).sum(0)
                sums[lab][k]["seq"] += g[k].sum(0).pow(2)
    return sums


def summarize(sums: dict, R: int, v_hat: dict | None, m: int, S: int) -> dict:
    out = {}
    for lab in ("true", "sampled"):
        per_group: dict[str, dict[str, float]] = {}
        for k in sums[lab]:
            g = group_of(k)
            d = per_group.setdefault(g, {"tok": 0.0, "seq": 0.0})
            d["tok"] += float(sums[lab][k]["tok"].sum())
            d["seq"] += float(sums[lab][k]["seq"].sum())
        tot = {"tok": sum(d["tok"] for d in per_group.values()), "seq": sum(d["seq"] for d in per_group.values())}
        per_group["all"] = tot
        out[lab] = {g: {"kappa": d["seq"] / max(d["tok"], 1e-30), "rho": (d["seq"] / max(d["tok"], 1e-30) - 1) / (R - 1)} for g, d in per_group.items()}
    if v_hat is not None:
        # per-sequence mean-loss empirical Fisher: F_seq = (1/S) sum_s (g_s / R)^2; v-hat target = F_seq / m in the noise-dominated regime
        f_seq = torch.cat([(sums["true"][k]["seq"] / (S * R * R)).flatten() for k in sums["true"]])
        f_tok = torch.cat([(sums["true"][k]["tok"] / (S * R)).flatten() for k in sums["true"]])
        v = torch.cat([v_hat[k].flatten() for k in sums["true"]])
        out["vhat"] = {
            "vhat_x_m_over_F_seq": float((v * m).norm() / f_seq.norm()),
            "vhat_x_m_x_R_over_F_tok": float((v * m * R).norm() / f_tok.norm()),
            "cos_vhat_F_seq": float(F.cosine_similarity(v, f_seq, dim=0)),
            "cos_vhat_F_tok": float(F.cosine_similarity(v, f_tok, dim=0)),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wikitext2")
    ap.add_argument("--context", type=int, nargs="+", default=[32, 64, 128, 256])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--probe_steps", type=int, nargs="+", default=[0, 100, 500, 1500])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--probe_sequences", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/lm_token_vs_sequence.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    max_ctx = max(args.context)
    train, val, _, tok = load_lm_datasets(args.dataset, "./data", max_ctx)
    tokens = train.tokens
    for R in args.context:
        torch.manual_seed(args.seed)
        gen = torch.Generator().manual_seed(args.seed)
        model = build_model("tiny_transformer", tok.vocab_size, R, 4, 4, 256, 0.0).to(dev)
        model.train()  # keeps the vmap-friendly (non-fused) attention path; dropout is 0
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, args.beta2))
        t0 = time.time()
        for step in range(args.steps + 1):
            if step in args.probe_steps:
                params = {k: v.detach() for k, v in model.named_parameters()}
                x, y = sample_windows(tokens, args.probe_sequences, R, gen)
                x, y = x.to(dev), y.to(dev)
                v_hat = None
                if step > 0:
                    v_hat = {k: opt.state[p]["exp_avg_sq"] / (1 - args.beta2**step) for k, p in model.named_parameters()}
                sums = probe(model, params, x, y, args.chunk)
                rec = {"R": R, "step": step, "S": args.probe_sequences, "m": args.batch, "seconds": time.time() - t0}
                rec.update(summarize(sums, R, v_hat, args.batch, args.probe_sequences))
                with torch.no_grad():
                    xv, yv = sample_windows(val.tokens, 256, R, gen)
                    lv = functional_call(model, params, (xv.to(dev),))
                    rec["val_loss"] = float(F.cross_entropy(lv.reshape(-1, lv.size(-1)), yv.to(dev).reshape(-1)))
                with open(args.out, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                kt, ks = rec["true"]["all"]["kappa"], rec["sampled"]["all"]["kappa"]
                print(f"R={R} step={step} val={rec['val_loss']:.3f} kappa_true={kt:.2f} kappa_sampled={ks:.2f} rho_true={rec['true']['all']['rho']:.3f} t={rec['seconds']:.0f}s", flush=True)
            if step == args.steps:
                break
            x, y = sample_windows(tokens, args.batch, R, gen)
            opt.zero_grad(set_to_none=True)
            logits = model(x.to(dev))
            F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.to(dev).reshape(-1)).backward()
            opt.step()


if __name__ == "__main__":
    main()
