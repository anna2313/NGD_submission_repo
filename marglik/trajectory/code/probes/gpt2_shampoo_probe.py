"""S3: Shampoo on a pretrained GPT-2 small fine-tuned on WikiText-103: the Kronecker identity for the accumulated factors
and the update direction (Kronecker-eFIM whitening vs polar factor) at 124M parameters.

Shampoo (EMA factors, inverse fourth roots, Adam-norm grafting) on the 2-D weights of the transformer blocks; embeddings,
LayerNorm and biases use AdamW. Probes on a subset of block matrices: per-sequence factor sums from n single-sequence
backward passes (F_L, F_R, Gbar), direct minibatch factors from K fresh batches (identity test), and the update directions
from the probe mean gradient.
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
from lm_shampoo_probe import Shampoo, erank, fcos, inv_root, polar  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--ckpts", type=int, nargs="+", default=[250, 500, 1000])
    ap.add_argument("--probe_n", type=int, default=512)
    ap.add_argument("--direct_K", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--precond_every", type=int, default=20)
    ap.add_argument("--blocks", type=int, nargs="+", default=[0, 5, 11])
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--text_chars", type=int, default=30_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="probes/results/gpt2_shampoo_probe.jsonl")
    args = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    ids = torch.tensor(tok(Path("data/wikitext-103-raw/wiki.train.raw").read_text()[: args.text_chars])["input_ids"])
    vids = torch.tensor(tok(Path("data/wikitext-103-raw/wiki.valid.raw").read_text())["input_ids"])
    L = args.length
    vgen = torch.Generator().manual_seed(999)
    vst = torch.randint(0, vids.numel() - L - 1, (128,), generator=vgen)
    xv = torch.stack([vids[s : s + L] for s in vst]).to(dev); yv = torch.stack([vids[s + 1 : s + L + 1] for s in vst]).to(dev)

    def batch(n, g):
        st = torch.randint(0, ids.numel() - L - 1, (n,), generator=g)
        return torch.stack([ids[s : s + L] for s in st]).to(dev), torch.stack([ids[s + 1 : s + L + 1] for s in st]).to(dev)

    def val_loss(model) -> float:
        model.eval()
        with torch.no_grad():
            tot = sum(float(F.cross_entropy(model(xv[i : i + 16]).logits.reshape(-1, 50257), yv[i : i + 16].reshape(-1), reduction="sum")) for i in range(0, 128, 16))
        model.train()
        return tot / (128 * L)

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(dev)
    model.train()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    is_block_mat = lambda n, p: p.dim() == 2 and n.startswith("transformer.h.")  # noqa: E731
    sh_params = [(n, p) for n, p in named if is_block_mat(n, p)]
    other = [p for n, p in named if not is_block_mat(n, p)]
    opt = Shampoo(sh_params, args.lr, 0.9, args.beta2, 1e-8, 0.0, args.precond_every, 1e-6, dev)
    for st in opt.state.values():  # float32 inverse roots: 48 matrices up to 3072^2 would not fit in float64
        st["Lp"], st["Rp"] = st["Lp"].float(), st["Rp"].float()
    adam = torch.optim.AdamW(other, lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, weight_decay=0.0)
    probe_names = [n for n, _ in sh_params if any(n.startswith(f"transformer.h.{b}.") for b in args.blocks) and ("c_attn" in n or "c_fc" in n or "mlp.c_proj" in n)]
    pdict = dict(sh_params)
    shapes = {n: tuple(pdict[n].shape) for n in probe_names}
    print(f"shampoo on {len(sh_params)} block matrices, probing {len(probe_names)}: {probe_names}", flush=True)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x, y = batch(args.m, gen)
        model.zero_grad(set_to_none=True)
        lg = model(x).logits
        loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1))
        loss.backward()
        del lg
        opt.step(args.lr)
        adam.step()
        if step % 50 == 0:
            print(f"step={step} loss={loss.item():.3f} t={time.time() - t0:.0f}s mem={torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        if step in args.ckpts:
            vl = val_loss(model)
            # per-sequence factor sums
            acc = {k: {"L": torch.zeros(shapes[k][0], shapes[k][0], device=dev, dtype=torch.float64), "R": torch.zeros(shapes[k][1], shapes[k][1], device=dev, dtype=torch.float64), "G": torch.zeros(*shapes[k], device=dev, dtype=torch.float64)} for k in probe_names}
            for _ in range(args.probe_n):
                x1, y1 = batch(1, gen)
                model.zero_grad(set_to_none=True)
                F.cross_entropy(model(x1).logits[0], y1[0]).backward()
                for k in probe_names:
                    G = pdict[k].grad.double()
                    acc[k]["L"] += G @ G.T; acc[k]["R"] += G.T @ G; acc[k]["G"] += G
            # direct minibatch factors (two halves)
            halves = []
            for _h in range(2):
                d = {k: {"L": 0, "R": 0} for k in probe_names}
                for _ in range(args.direct_K // 2):
                    x, y = batch(args.m, gen)
                    model.zero_grad(set_to_none=True)
                    lg = model(x).logits
                    F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1)).backward()
                    del lg
                    for k in probe_names:
                        G = pdict[k].grad.double()
                        d[k]["L"] = d[k]["L"] + G @ G.T; d[k]["R"] = d[k]["R"] + G.T @ G
                halves.append({k: {s: v / (args.direct_K // 2) for s, v in d[k].items()} for k in probe_names})
            model.zero_grad(set_to_none=True)
            n, m = args.probe_n, args.m
            layers, agg = {}, {}
            for k in probe_names:
                F_L, F_R, Gbar = acc[k]["L"] / n, acc[k]["R"] / n, acc[k]["G"] / n
                GG_L = (n * Gbar @ Gbar.T - F_L) / (n - 1)
                GG_R = (n * Gbar.T @ Gbar - F_R) / (n - 1)
                tgt_L, tgt_R = (F_L - GG_L) / m + GG_L, (F_R - GG_R) / m + GG_R
                dir_L = 0.5 * (halves[0][k]["L"] + halves[1][k]["L"]); dir_R = 0.5 * (halves[0][k]["R"] + halves[1][k]["R"])
                L_hat, R_hat = opt.factors(k)
                L_hat, R_hat = L_hat.double(), R_hat.double()
                U_sh = opt.state[k]["Lp"].double() @ Gbar @ opt.state[k]["Rp"].double()
                U_muon = polar(Gbar)
                U_ef = inv_root(F_L, 0.25, 1e-6) @ Gbar @ inv_root(F_R, 0.25, 1e-6)
                hL, hR = fcos(halves[0][k]["L"], halves[1][k]["L"]), fcos(halves[0][k]["R"], halves[1][k]["R"])
                rec = {"shape": shapes[k], "identity_cos_L": fcos(dir_L, tgt_L), "identity_cos_R": fcos(dir_R, tgt_R),
                       "identity_cos_corrected_L": fcos(dir_L, tgt_L) / math.sqrt(max(0.5 * (1 + hL), 1e-12)), "identity_cos_corrected_R": fcos(dir_R, tgt_R) / math.sqrt(max(0.5 * (1 + hR), 1e-12)),
                       "direct_halves_cos_L": hL, "direct_halves_cos_R": hR,
                       "identity_log10_ratio_L": math.log10(float(dir_L.norm() / tgt_L.norm())), "identity_log10_ratio_R": math.log10(float(dir_R.norm() / tgt_R.norm())),
                       "signal_share_L": float(GG_L.trace() / tgt_L.trace().clamp_min(1e-30)), "B_probe_L": float((F_L - GG_L).trace() / GG_L.trace().clamp_min(1e-30)),
                       "log10_Lm_over_FL": math.log10(max(float(L_hat.trace() * m / F_L.trace().clamp_min(1e-30)), 1e-30)),
                       "cos_Lhat_FL": fcos(L_hat, F_L), "cos_Lhat_target": fcos(L_hat, tgt_L), "cos_Rhat_FR": fcos(R_hat, F_R),
                       "erank_Lhat": erank(L_hat), "erank_FL": erank(F_L), "erank_GG": erank(GG_L),
                       "cos_sh_muon": fcos(U_sh, U_muon), "cos_sh_ef": fcos(U_sh, U_ef), "cos_ef_muon": fcos(U_ef, U_muon), "cos_sh_grad": fcos(U_sh, Gbar), "cos_muon_grad": fcos(U_muon, Gbar)}
                layers[k] = rec
                for key in ("identity_cos_corrected_L", "identity_cos_corrected_R", "direct_halves_cos_L", "signal_share_L", "B_probe_L", "cos_sh_muon", "cos_sh_ef", "cos_ef_muon", "cos_Lhat_FL"):
                    agg.setdefault(key, []).append(rec[key])
                del L_hat, R_hat, U_sh, U_muon, U_ef, F_L, F_R, GG_L, GG_R, tgt_L, tgt_R, dir_L, dir_R
            del acc, halves
            torch.cuda.empty_cache()
            summary = {key: sum(v) / len(v) for key, v in agg.items()}
            summary["identity_cos_corrected_min"] = min(min(agg["identity_cos_corrected_L"]), min(agg["identity_cos_corrected_R"]))
            out = {"m": m, "beta2": args.beta2, "lr": args.lr, "step": step, "val_loss": vl, "seconds": time.time() - t0, "summary": summary, "layers": layers}
            with open(args.out, "a") as fh:
                fh.write(json.dumps(out) + "\n")
            print(f"RESULT m={m} step={step} val={vl:.3f} identity corrected(min)={summary['identity_cos_corrected_min']:.3f} halves={summary['direct_halves_cos_L']:.3f} signal_share={summary['signal_share_L']:.3f} "
                  f"B_probe={summary['B_probe_L']:.0f} cos(sh,eF)={summary['cos_sh_ef']:.3f} cos(sh,muon)={summary['cos_sh_muon']:.3f} cos(eF,muon)={summary['cos_ef_muon']:.3f} cos(Lhat,FL)={summary['cos_Lhat_FL']:.3f}", flush=True)


if __name__ == "__main__":
    main()
