"""kappa = sum_s |sum_r g_{s,r}|^2 / sum_{s,r} |g_{s,r}|^2 on pretrained GPT-2 small, WikiText-103 text.

One backward per token (no vmap: 124M parameters), accumulating per-tensor sums on the GPU.
True next tokens and tokens sampled from the model's predictive given the data prefix.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast


def group_of(name: str) -> str:
    if "wte" in name:
        return "token_emb"
    if "wpe" in name:
        return "pos_emb"
    if "ln" in name:
        return "layernorm"
    if "attn" in name:
        return "attention"
    if "mlp" in name:
        return "mlp"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--text", default="data/wikitext-103-raw/wiki.valid.raw")
    ap.add_argument("--sequences", type=int, default=32)
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="probes/results/gpt2_token_vs_sequence.jsonl")
    args = ap.parse_args()
    dev = "cuda"
    tok = GPT2TokenizerFast.from_pretrained(args.model)
    model = GPT2LMHeadModel.from_pretrained(args.model).to(dev)
    model.eval()
    model.transformer.wte.weight.requires_grad_(True)
    text = Path(args.text).read_text()
    ids = torch.tensor(tok(text[: 20_000_000])["input_ids"])
    g = torch.Generator().manual_seed(args.seed)
    starts = torch.randint(0, ids.numel() - args.length - 1, (args.sequences,), generator=g)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    sums = {lab: {n: {"tok": torch.zeros_like(p), "seq": torch.zeros_like(p)} for n, p in zip(names, params)} for lab in ("true", "sampled")}
    t0 = time.time()
    for si, st in enumerate(starts):
        seq = ids[st : st + args.length + 1].to(dev)
        x, y_true = seq[:-1].unsqueeze(0), seq[1:]
        with torch.no_grad():
            logits = model(x).logits[0]
            y_samp = torch.distributions.Categorical(logits=logits).sample()
        for lab, y in (("true", y_true), ("sampled", y_samp)):
            acc = [torch.zeros_like(p) for p in params]
            for r in range(args.length):
                model.zero_grad(set_to_none=True)
                logits = model(x).logits[0]
                F.cross_entropy(logits[r].unsqueeze(0), y[r].unsqueeze(0)).backward()
                for n, p, a in zip(names, params, acc):
                    sums[lab][n]["tok"].add_(p.grad.pow(2))
                    a.add_(p.grad)
            for n, a in zip(names, acc):
                sums[lab][n]["seq"].add_(a.pow(2))
        print(f"sequence {si + 1}/{args.sequences} t={time.time() - t0:.0f}s", flush=True)
    rec = {"model": args.model, "S": args.sequences, "R": args.length}
    for lab in ("true", "sampled"):
        per = {}
        for n in names:
            d = per.setdefault(group_of(n), {"tok": 0.0, "seq": 0.0})
            d["tok"] += float(sums[lab][n]["tok"].sum())
            d["seq"] += float(sums[lab][n]["seq"].sum())
        per["all"] = {"tok": sum(d["tok"] for d in per.values()), "seq": sum(d["seq"] for d in per.values())}
        rec[lab] = {k: {"kappa": d["seq"] / d["tok"], "rho": (d["seq"] / d["tok"] - 1) / (args.length - 1)} for k, d in per.items()}
        print(lab, {k: round(v["kappa"], 2) for k, v in rec[lab].items()}, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
