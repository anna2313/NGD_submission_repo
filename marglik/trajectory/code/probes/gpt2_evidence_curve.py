"""G1b: static Laplace evidence curves on GPT-2 at the weights of a fixed-precision fine-tuning run.

Trains GPT-2 small as in gpt2_marglik_closed.py with a fixed global log10 delta (the validation-best one from the G1
grid), then evaluates the diagonal Laplace log evidence over a grid of global delta with curvature N R^2 F (probe) and
N R^2 m v_hat (accumulator), prior centred at the pretrained weights. The evidence peak is compared with the
validation-best delta of the G1 grid.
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
from gpt2_marglik_closed import group_of  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=2048)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="R15: micro-batches per step (m must be divisible); v-hat is identical to a single batch of m")
    ap.add_argument("--fixed_log10_delta", type=float, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--probe_n", type=int, default=512)
    ap.add_argument("--grid", type=float, nargs="+", default=[0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7])
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--text_chars", type=int, default=30_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="probes/results/gpt2_evidence_curve.jsonl")
    args = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    ids = torch.tensor(tok(Path("data/wikitext-103-raw/wiki.train.raw").read_text()[: args.text_chars])["input_ids"])
    vids = torch.tensor(tok(Path("data/wikitext-103-raw/wiki.valid.raw").read_text())["input_ids"])
    L = args.length; R = L; N = args.n_train
    dgen = torch.Generator().manual_seed(1234)
    st_tr = torch.randint(0, ids.numel() - L - 1, (N,), generator=dgen)
    xs = torch.stack([ids[s : s + L] for s in st_tr]); ys = torch.stack([ids[s + 1 : s + L + 1] for s in st_tr])
    vgen = torch.Generator().manual_seed(999)
    vst = torch.randint(0, vids.numel() - L - 1, (256,), generator=vgen)
    xv = torch.stack([vids[s : s + L] for s in vst]); yv = torch.stack([vids[s + 1 : s + L + 1] for s in vst])

    def mean_loss(model, X, Y, bs=16) -> float:
        model.eval()
        with torch.no_grad():
            tot = sum(float(F.cross_entropy(model(X[i : i + bs].to(dev)).logits.reshape(-1, 50257), Y[i : i + bs].to(dev).reshape(-1), reduction="sum")) for i in range(0, X.size(0), bs))
        model.train()
        return tot / (X.size(0) * L)

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(dev)
    model.train()
    named = [(n, p) for n, p in model.named_parameters()]
    theta0 = [p.detach().clone() for _, p in named]
    groups = sorted({group_of(n) for n in names} if (names := [n for n, _ in named]) else set())
    gid = {g: i for i, g in enumerate(groups)}
    gidx = torch.cat([torch.full((p.numel(),), gid[group_of(n)], dtype=torch.long) for n, p in named]).to(dev)
    opt = torch.optim.Adam([p for _, p in named], lr=args.lr, betas=(0.9, args.beta2), eps=1e-8)
    delta = 10 ** args.fixed_log10_delta
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N, (args.m,), generator=gen)
        opt.zero_grad(set_to_none=True)
        mb = args.m // args.accum
        for j in range(args.accum):  # gradient accumulation: the summed gradient equals the single-batch mean gradient
            sl = idx[j * mb : (j + 1) * mb]
            lg = model(xs[sl].to(dev)).logits
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), ys[sl].to(dev).reshape(-1)) / args.accum
            del lg
            loss.backward()
        prior = sum((delta / (2 * N * R)) * (p - theta0[i]).pow(2).sum() for i, (_, p) in enumerate(named))
        prior.backward()
        opt.step()
        if step % 500 == 0:
            print(f"step={step} val={mean_loss(model, xv, yv):.4f} t={time.time() - t0:.0f}s", flush=True)
    final_val, final_train = mean_loss(model, xv, yv), mean_loss(model, xs, ys)
    # curvatures
    bc2 = 1 - args.beta2**args.steps
    v = torch.cat([(opt.state[p]["exp_avg_sq"] / bc2).flatten() for _, p in named]).double()
    sum_g2 = torch.zeros(v.numel(), device=dev, dtype=torch.float32)
    pidx = torch.randint(0, N, (args.probe_n,), generator=gen)
    for i in pidx.tolist():
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(xs[i : i + 1].to(dev)).logits[0], ys[i].to(dev)).backward()
        g = torch.cat([p.grad.flatten() for _, p in named])
        sum_g2 += g * g
        del g
    opt.zero_grad(set_to_none=True)
    Fd = (sum_g2 / args.probe_n).double()
    del sum_g2
    theta_sh = torch.cat([(p.detach() - t0_).flatten() for (_, p), t0_ in zip(named, theta0)]).double()
    th2 = torch.zeros(len(groups), dtype=torch.float64, device=dev).index_add_(0, gidx, theta_sh.pow(2))
    P = torch.zeros(len(groups), dtype=torch.float64, device=dev).index_add_(0, gidx, torch.ones_like(theta_sh))
    scale = N * R * R
    curves = {}
    for name, curv in (("probe_ef", scale * Fd), ("m_vhat", scale * args.m * v)):
        pts = []
        for ld in args.grid:
            d = 10.0 ** ld
            logml = float((-0.5 * d * th2 + 0.5 * P * math.log(d)).sum() - 0.5 * (curv + d).log().sum())
            gam = torch.zeros(len(groups), dtype=torch.float64, device=dev).index_add_(0, gidx, curv / (curv + d))
            pts.append({"log10_delta": ld, "logml": logml, "gamma_over_P": (gam / P).tolist()})
        curves[name] = pts
        best = max(pts, key=lambda q: q["logml"])
        print(f"{name}: evidence peak at log10 delta = {best['log10_delta']} (gamma/P {' '.join(f'{x:.2f}' for x in best['gamma_over_P'])})", flush=True)
    out = {"model": "gpt2", "fixed_log10_delta": args.fixed_log10_delta, "final_val": final_val, "final_train": final_train, "groups": groups, "N": N, "m": args.m, "accum": args.accum,
           "log10_theta2_over_P": (th2 / P).log10().tolist(), "curves": curves, "cos_v_F": float(F.cosine_similarity(v, Fd, dim=0)), "seconds": time.time() - t0}
    with open(args.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(f"RESULT fixed={args.fixed_log10_delta} val={final_val:.4f} train={final_train:.4f} cos(v,F)={out['cos_v_F']:.3f}", flush=True)


if __name__ == "__main__":
    main()
