"""S2: the noise-scale collapse and regimes while fine-tuning GPT-2 small on WikiText-103 (GPT-2 tokens, context 128).
AdamW, constant lr, m in --batches, --steps steps; every --probe_every steps: per-sequence gradients on --probe_n fresh
training sequences (one backward each) give F (mean squared per-sequence gradient) and gbar; Adam's bias-corrected
v-hat is compared with F (cosine, norm ratio) and the implied noise scale B_v = m/(m||v||/||F|| - 1) is recorded next to
the probe-side B = tr(F - gbar^2)/tr(gbar^2). Validation loss on 256 held-out sequences at every probe."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="+", default=[8, 32])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per step; m must be divisible")
    ap.add_argument("--probe_every", type=int, default=250)
    ap.add_argument("--probe_n", type=int, default=256)
    ap.add_argument("--mean_n", type=int, default=0, help="sequences for the batched mean-gradient probe (0 = off)")
    ap.add_argument("--mean_batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--text_chars", type=int, default=30_000_000)
    ap.add_argument("--out", default="probes/results/gpt2_collapse.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    text = Path("data/wikitext-103-raw/wiki.train.raw").read_text()
    ids = torch.tensor(tok(text[: args.text_chars])["input_ids"])
    vtext = Path("data/wikitext-103-raw/wiki.valid.raw").read_text()
    vids = torch.tensor(tok(vtext)["input_ids"])
    L = args.length
    vgen = torch.Generator().manual_seed(999)
    vst = torch.randint(0, vids.numel() - L - 1, (256,), generator=vgen)
    xv = torch.stack([vids[s : s + L] for s in vst]).to(dev); yv = torch.stack([vids[s + 1 : s + L + 1] for s in vst]).to(dev)

    def val_loss(model) -> float:
        model.eval()
        with torch.no_grad():
            tot = 0.0
            for i in range(0, 256, 16):
                lg = model(xv[i : i + 16]).logits
                tot += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), yv[i : i + 16].reshape(-1), reduction="sum"))
        model.train()
        return tot / (256 * L)

    for m in args.batches:
        torch.manual_seed(args.seed)
        gen = torch.Generator().manual_seed(args.seed)
        pgen = torch.Generator().manual_seed(args.seed + 1)  # separate stream: keeps the training batches identical to runs without --mean_n
        model = GPT2LMHeadModel.from_pretrained("gpt2").to(dev)
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, weight_decay=args.weight_decay)
        t0 = time.time()
        for step in range(1, args.steps + 1):
            st = torch.randint(0, ids.numel() - L - 1, (m,), generator=gen)
            x = torch.stack([ids[s : s + L] for s in st]).to(dev); y = torch.stack([ids[s + 1 : s + L + 1] for s in st]).to(dev)
            opt.zero_grad(set_to_none=True)
            mb = m // args.accum  # gradient accumulation: identical v-hat to a single batch of m (squares the mean gradient)
            loss_val = 0.0
            for j in range(args.accum):
                lg = model(x[j * mb : (j + 1) * mb]).logits
                loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y[j * mb : (j + 1) * mb].reshape(-1)) / args.accum
                loss.backward()
                loss_val += float(loss)
                del lg, loss
            opt.step()
            if step % args.probe_every == 0:
                bc2 = 1 - args.beta2**step
                v = torch.cat([(opt.state[p]["exp_avg_sq"] / bc2).flatten() for p in params]).float()
                sum_g = torch.zeros_like(v); sum_g2 = torch.zeros_like(v)  # float32 accumulators (124M x 3 x 4 B)
                for _ in range(args.probe_n):
                    s = int(torch.randint(0, ids.numel() - L - 1, (1,), generator=gen))
                    x1 = ids[s : s + L].unsqueeze(0).to(dev); y1 = ids[s + 1 : s + L + 1].to(dev)
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(model(x1).logits[0], y1).backward()
                    g = torch.cat([p.grad.flatten() for p in params])
                    sum_g += g; sum_g2 += g * g
                    del g
                opt.zero_grad(set_to_none=True)
                n = args.probe_n
                Fd = (sum_g2 / n).double()
                gbar = (sum_g / n).double()
                del sum_g, sum_g2
                gb2 = ((n * gbar * gbar) - Fd) / (n - 1)  # unbiased gbar^2 per coordinate
                v = v.double()
                trF, trg = float(Fd.sum()), float(gb2.clamp_min(0).sum())
                B_probe = (trF - trg) / max(trg, 1e-30)
                B_probe_mean, trg_mean = float("nan"), float("nan")
                del gbar, gb2  # free 2 GB of float64 before the batched probe (OOM otherwise at mean_batch 32)
                if args.mean_n > 0:
                    # gbar from batched gradients: noise variance (F - gbar^2)/N_mean per coordinate, so the floor on B is ~N_mean
                    mbp = args.mean_batch
                    nb = args.mean_n // mbp
                    sum_gm = torch.zeros_like(Fd, dtype=torch.float32)
                    for _ in range(nb):
                        stp = torch.randint(0, ids.numel() - L - 1, (mbp,), generator=pgen)
                        xp = torch.stack([ids[s_ : s_ + L] for s_ in stp]).to(dev); yp = torch.stack([ids[s_ + 1 : s_ + L + 1] for s_ in stp]).to(dev)
                        opt.zero_grad(set_to_none=True)
                        lgp = model(xp).logits
                        F.cross_entropy(lgp.reshape(-1, lgp.size(-1)), yp.reshape(-1)).backward()
                        sum_gm += torch.cat([p.grad.flatten() for p in params])
                        del lgp
                    opt.zero_grad(set_to_none=True)
                    Nm = nb * mbp
                    tr_gm2 = float((sum_gm.double() / nb).pow(2).sum())
                    del sum_gm
                    trg_mean = (tr_gm2 - trF / Nm) / (1 - 1 / Nm)  # unbiased tr gbar^2: E[tr ghat^2] = tr gbar^2 + tr(F - gbar^2)/Nm
                    B_probe_mean = (trF - trg_mean) / max(trg_mean, 1e-30)
                ratio = float(v.norm() / Fd.norm())
                x_ = m * ratio
                B_v = m / (x_ - 1) if x_ > 1 else float("inf")
                tr_ratio = float(v.sum() * m / trF)
                B_v_tr = m / (tr_ratio - 1) if tr_ratio > 1 else float("inf")
                cosv = float(F.cosine_similarity(v, Fd, dim=0))
                rec = {"m": m, "step": step, "val_loss": val_loss(model), "train_loss": loss_val, "beta2": args.beta2, "accum": args.accum, "cos_vF": cosv, "vm_over_F_norm": x_, "vm_over_F_trace": tr_ratio,
                       "B_v_norm": B_v, "B_v_trace": B_v_tr, "B_probe": B_probe, "B_probe_mean": B_probe_mean, "signal_share_mean": trg_mean / trF, "mean_n": args.mean_n, "signal_share": trg / trF, "seconds": time.time() - t0}
                del v, Fd
                torch.cuda.empty_cache()
                with open(args.out, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(f"RESULT m={m} step={step} val={rec['val_loss']:.4f} cos(v,F)={cosv:.3f} v·m/F(trace)={tr_ratio:.2f} B_v={B_v_tr:.0f} B_probe={B_probe:.0f} B_probe_mean={B_probe_mean:.0f} t={rec['seconds']:.0f}s", flush=True)
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
