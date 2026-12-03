"""T6f: is the runaway where the Laplace evidence really peaks? Train with a FIXED prior precision (default 10^1, the best
oracle), then at the end evaluate the diagonal-Laplace log evidence over a grid of one global log10 delta for three
curvatures (probe eFIM, sampled-label MC Fisher, m v-hat), reporting gamma/P and the MacKay fixed point delta = gamma/||theta||^2.
Also the per-group fixed-point iteration from the trained weights. No training-loop feedback is involved."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parent if (HERE.parent / "language_model_experiments").exists() else Path.cwd()
sys.path.insert(0, str(REPO))
from language_model_experiments.data import load_lm_datasets  # noqa: E402
from language_model_experiments.models import build_model  # noqa: E402
from lm_marglik_closed_v3 import LaplaceObjective, probe_sums  # noqa: E402
from lm_probe_size import group_of, sample_windows  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=8192)
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--fixed_log10_delta", type=float, default=1.0)
    ap.add_argument("--probe_n", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="probes/results/lm_marglik_evidence_curve.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    R = 128
    train, val, _, tok = load_lm_datasets("wikitext103", "./data", R)
    dgen = torch.Generator().manual_seed(1234)
    xs, ys = sample_windows(train.tokens, args.n_train, R, dgen)
    xs, ys = xs.to(dev), ys.to(dev)
    N = args.n_train
    xv, yv = sample_windows(val.tokens, 1024, R, torch.Generator().manual_seed(999))
    xv, yv = xv.to(dev), yv.to(dev)

    def mean_loss(model, X, Y) -> float:
        with torch.no_grad():
            tot = 0.0
            for i in range(0, X.size(0), 256):
                lv = model(X[i : i + 256])
                tot += float(F.cross_entropy(lv.reshape(-1, lv.size(-1)), Y[i : i + 256].reshape(-1), reduction="sum"))
            return tot / (X.size(0) * R)

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    model = build_model("tiny_transformer", tok.vocab_size, R, 4, 4, 256, 0.0).to(dev)
    model.train()
    names = [n for n, _ in model.named_parameters()]
    names2d = [n for n, p in model.named_parameters() if p.dim() == 2]
    shapes = {n: tuple(p.shape) for n, p in model.named_parameters() if p.dim() == 2}
    groups = sorted({group_of(n) for n in names})
    gid = {g: i for i, g in enumerate(groups)}
    param_group = [gid[group_of(n)] for n in names]
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, args.beta2), eps=1e-8)
    delta = 10.0**args.fixed_log10_delta
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N, (args.m,), generator=gen).to(dev)
        model.zero_grad(set_to_none=True)
        logits = model(xs[idx])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ys[idx].reshape(-1))
        prior = sum((delta / (2 * N)) * p.pow(2).sum() for p in model.parameters())
        (loss + prior).backward()
        opt.step()
        if step % 1000 == 0:
            print(f"step {step} val {mean_loss(model, xv, yv):.4f} train {mean_loss(model, xs, ys):.4f}", flush=True)
    params = {k: v.detach() for k, v in model.named_parameters()}
    bc2 = 1 - args.beta2**args.steps
    curvs = {}
    curvs["probe_ef"], _ = probe_sums(model, params, names, names2d, shapes, xs, ys, args.probe_n, gen, args.chunk, dev, False)
    curvs["mc_fisher"], _ = probe_sums(model, params, names, names2d, shapes, xs, ys, args.probe_n, gen, args.chunk, dev, False, sampled=True)
    curvs["m_vhat"] = args.m * torch.cat([(opt.state[p]["exp_avg_sq"] / bc2).flatten() for p in model.parameters()]).double()
    theta = torch.cat([p.detach().flatten() for p in model.parameters()]).double()
    gidx = torch.cat([torch.full((p.numel(),), param_group[i], dtype=torch.long) for i, p in enumerate(model.parameters())]).to(dev)
    th2_g = torch.zeros(len(groups), dtype=torch.float64, device=dev).index_add_(0, gidx, theta.pow(2))
    P_g = torch.zeros(len(groups), dtype=torch.float64, device=dev).index_add_(0, gidx, torch.ones_like(theta))
    scale = N * R * R
    grid = [x / 2 for x in range(-2, 19)]  # log10 delta -1 .. 9
    out = {"fixed_log10_delta": args.fixed_log10_delta, "final_val": mean_loss(model, xv, yv), "final_train": mean_loss(model, xs, ys), "groups": groups,
           "log10_theta2_over_P": ((th2_g / P_g).log10()).tolist(), "curves": {}, "fixed_point": {}}
    for name, c in curvs.items():
        obj = LaplaceObjective(model, groups, gid, scale, c, None, dev)
        curve = []
        for l10 in grid:
            ld = torch.full((len(groups),), l10 * math.log(10), dtype=torch.float64, device=dev)
            curve.append({"log10_delta": l10, "logml": float(obj.logml(ld)), "gamma_over_P": obj.gamma_over_P(ld)})
        out["curves"][name] = curve
        best = max(curve, key=lambda r: r["logml"])
        # per-group MacKay fixed point from the trained weights, 30 iterations from delta = 10
        ld = torch.full((len(groups),), math.log(10.0), dtype=torch.float64, device=dev)
        H = (scale * c).clamp_min(0)
        for _ in range(30):
            d = ld.exp()
            gam = torch.zeros(len(groups), dtype=torch.float64, device=dev).index_add_(0, gidx, H / (H + d[gidx]))
            ld = (gam / th2_g).clamp_min(1e-30).log()
        out["fixed_point"][name] = (ld / math.log(10)).tolist()
        print(f"{name}: evidence peak at global log10 delta {best['log10_delta']:+.1f} (gamma/P attention {best['gamma_over_P'][gid['attention']]:.3f}); "
              f"per-group fixed point log10 delta " + " ".join(f"{g}:{v:+.2f}" for g, v in zip(groups, out["fixed_point"][name])), flush=True)
        print("   " + " ".join(f"{r['log10_delta']:+.1f}:{r['logml']:.0f}" for r in curve), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(f"RESULT fixed log10 delta {args.fixed_log10_delta:g}: val {out['final_val']:.4f} train {out['final_train']:.4f}; log10 ||theta||^2/P per group " + " ".join(f"{g}:{v:+.2f}" for g, v in zip(groups, out["log10_theta2_over_P"])), flush=True)


if __name__ == "__main__":
    main()
