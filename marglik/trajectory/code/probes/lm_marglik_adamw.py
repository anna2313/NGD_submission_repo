"""T7: bridging decoupled weight decay and the marginal likelihood.

AdamW:   theta <- theta - lr [ m_hat/(sqrt(v_hat)+eps) + lambda_g theta ].
Adam with a coupled Gaussian prior of per-coordinate precision Lambda_i (loss + sum_i Lambda_i theta_i^2 / (2 N R)):
         theta <- theta - lr [ m_hat + Lambda theta/(N R) ] / (sqrt(v_hat)+eps)   (slowly varying theta).
The two coincide iff   Lambda_i = lambda_g * N R * (sqrt(v_hat_i) + eps):  decoupled decay is a Gaussian prior whose
precision is proportional to sqrt(v_hat) per coordinate, i.e. (by the identity) to sqrt(F/m) in the noise regime.
With that prior the diagonal Laplace evidence is, per group,
   log p(D | lambda_g) = const - 1/2 lambda_g sum_i c_i theta_i^2 + 1/2 P_g log lambda_g - 1/2 sum_i log(H_i + lambda_g c_i),
   c_i = N R (sqrt(v_hat_i) + eps),  H_i = N R^2 F_i  (probe) or N R^2 m v_hat_i (accumulator),
and lambda_g (the AdamW weight-decay coefficient of the group) can be learned online exactly like delta_g in the coupled loop.
Arms: fixed lambda (AdamW grid, oracle), adamw_free (H from m v_hat), adamw_probe (H from the per-sequence probe).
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
from lm_marglik_closed_v4 import probe_sums  # noqa: E402
from lm_optimizers_compare import Muon  # noqa: E402
from lm_shampoo_probe import Shampoo  # noqa: E402
from lm_probe_size import group_of, sample_windows  # noqa: E402


class AdamWLaplace:
    """Diagonal Laplace evidence with prior precision Lambda_i = lambda_g c_i."""

    def __init__(self, model, param_group, n_groups, H: torch.Tensor, c: torch.Tensor):
        theta = torch.cat([p.detach().flatten() for p in model.parameters()]).double()
        self.H, self.c = H.double().clamp_min(0), c.double()
        self.slices, off = [], 0  # (group, offset, numel) per parameter: slice reductions, no large gather/scatter
        for i, p in enumerate(model.parameters()):
            self.slices.append((param_group[i], off, p.numel()))
            off += p.numel()
        self.th2c = torch.zeros(n_groups, dtype=torch.float64, device=theta.device)
        self.P = torch.zeros(n_groups, dtype=torch.float64, device=theta.device)
        for g, o, n in self.slices:
            self.th2c[g] += (self.c[o : o + n] * theta[o : o + n].pow(2)).sum()
            self.P[g] += n

    def logml(self, log_lam: torch.Tensor) -> torch.Tensor:
        lam = log_lam.exp()
        val = (-0.5 * lam * self.th2c + 0.5 * self.P * log_lam).sum()
        for g, o, n in self.slices:
            val = val - 0.5 * (self.H[o : o + n] + lam[g] * self.c[o : o + n]).log().sum()
        return val

    def gamma_over_P(self, log_lam: torch.Tensor) -> list[float]:
        lam = log_lam.exp()
        gam = torch.zeros_like(self.P)
        for g, o, n in self.slices:
            h = self.H[o : o + n]
            gam[g] += (h / (h + lam[g] * self.c[o : o + n])).sum()
        return (gam / self.P).tolist()

    def implied_log10_delta(self, log_lam: torch.Tensor) -> list[float]:
        """Group-mean log10 of the implied coupled precision Lambda_i, for comparison with the coupled loop's delta_g."""
        lam = log_lam.exp()
        out = torch.zeros_like(self.P)
        for g, o, n in self.slices:
            out[g] += (lam[g] * self.c[o : o + n]).log10().sum()
        return (out / self.P).tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=8192)
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--arm", default="adamw_free", choices=["adamw_free", "adamw_probe", "fixed", "none"])
    ap.add_argument("--optimizer", default="adam", choices=["adam", "shampoo", "muon"], help="decoupled decay lambda_g applied as p *= 1 - lr lambda_g after the step for shampoo/muon (AdamW built-in for adam)")
    ap.add_argument("--fixed_lambda", type=float, default=None)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--burnin", type=int, default=500)
    ap.add_argument("--update_every", type=int, default=500)
    ap.add_argument("--hyper_steps", type=int, default=50)
    ap.add_argument("--hyper_lr", type=float, default=0.1)
    ap.add_argument("--init_lambda", type=float, default=1.0)
    ap.add_argument("--freeze_c", action="store_true", help="fix the sqrt(v) prior scale c_i at the first hyper-update (static sqrt(v) prior)")
    ap.add_argument("--probe_n", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="probes/results/lm_marglik_adamw.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    R = 128
    train, val, _, tok = load_lm_datasets("wikitext103", "./data", R)
    dgen = torch.Generator().manual_seed(1234)
    xs, ys = sample_windows(train.tokens, args.n_train, R, dgen)
    xs, ys = xs.to(dev), ys.to(dev)
    N = args.n_train
    vgen = torch.Generator().manual_seed(999)
    xv, yv = sample_windows(val.tokens, 1024, R, vgen)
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
    lam0 = args.fixed_lambda if args.arm == "fixed" else (0.0 if args.arm == "none" else args.init_lambda)
    pgs = [{"params": [p for n, p in model.named_parameters() if group_of(n) == g], "weight_decay": lam0} for g in groups]
    if args.optimizer == "adam":
        opt = torch.optim.AdamW(pgs, lr=args.lr, betas=(0.9, args.beta2), eps=args.eps)
    elif args.optimizer == "shampoo":
        opt = Shampoo(model.named_parameters(), args.lr, 0.9, args.beta2, args.eps, 0.0, 5, 1e-6, dev)
    else:
        opt = Muon(model.named_parameters(), 0.9, args.beta2, args.eps, 0.0)
    lam_vec = [lam0] * len(groups)
    log_lam = torch.full((len(groups),), math.log(max(lam0, 1e-30)), dtype=torch.float64, device=dev)
    history = []
    c_frozen = None
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N, (args.m,), generator=gen).to(dev)
        model.zero_grad(set_to_none=True)
        logits = model(xs[idx])
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), ys[idx].reshape(-1)).backward()
        if args.optimizer == "adam":
            opt.step()
        else:
            opt.step(args.lr)
            with torch.no_grad():
                for i, p in enumerate(model.parameters()):
                    p.mul_(1 - args.lr * lam_vec[param_group[i]])
        if step % args.update_every == 0:
            rec = {"step": step, "val_loss": mean_loss(model, xv, yv), "train_loss_full": mean_loss(model, xs, ys)}
            if args.arm in ("adamw_free", "adamw_probe") and step >= args.burnin:
                bc2 = 1 - args.beta2**step
                if args.optimizer == "adam":
                    v = torch.cat([(opt.state[p]["exp_avg_sq"] / bc2).flatten() for p in model.parameters()]).double()
                else:
                    v = torch.cat([(opt.state[n]["v"] / bc2).flatten() for n, _ in model.named_parameters()]).double()
                c_now = N * R * (v.sqrt() + args.eps)
                c = c_frozen if (args.freeze_c and c_frozen is not None) else c_now
                if args.freeze_c and c_frozen is None:
                    c_frozen = c_now.clone()
                if args.arm == "adamw_probe":
                    params = {k: t.detach() for k, t in model.named_parameters()}
                    diag_curv, _ = probe_sums(model, params, names, names2d, shapes, xs, ys, args.probe_n, gen, args.chunk, dev, False)
                    H = N * R * R * diag_curv.double()
                else:
                    H = N * R * R * args.m * v
                obj = AdamWLaplace(model, param_group, len(groups), H, c)
                ll = log_lam.clone().requires_grad_(True)
                hopt = torch.optim.Adam([ll], lr=args.hyper_lr)
                for _ in range(args.hyper_steps):
                    hopt.zero_grad()
                    (-obj.logml(ll)).backward()
                    hopt.step()
                log_lam = ll.detach()
                lam_vec = [float(x) for x in log_lam.exp().tolist()]
                if args.optimizer == "adam":
                    for g, pg in zip(groups, opt.param_groups):
                        pg["weight_decay"] = lam_vec[gid[g]]
                rec.update({"log10_lambda": (log_lam / math.log(10)).tolist(), "implied_log10_delta": obj.implied_log10_delta(log_lam), "gamma_over_P": obj.gamma_over_P(log_lam), "logml": float(obj.logml(log_lam))})
                print(f"{args.arm} step={step} val={rec['val_loss']:.4f} train={rec['train_loss_full']:.4f} log10 lambda=" + " ".join(f"{g}:{x:+.2f}" for g, x in zip(groups, rec["log10_lambda"])) + " | implied log10 delta=" + " ".join(f"{x:+.2f}" for x in rec["implied_log10_delta"]), flush=True)
            else:
                print(f"{args.arm} step={step} val={rec['val_loss']:.4f} train={rec['train_loss_full']:.4f}", flush=True)
            history.append(rec)
    out = {"arm": args.arm + ("_freezec" if args.freeze_c else ""), "optimizer": args.optimizer, "fixed_lambda": args.fixed_lambda, "N": N, "m": args.m, "steps": args.steps, "groups": groups, "seed": args.seed, "lr": args.lr, "beta2": args.beta2,
           "final_val_loss": mean_loss(model, xv, yv), "final_train_loss": mean_loss(model, xs, ys),
           "final_log10_lambda": (log_lam / math.log(10)).tolist() if args.arm.startswith("adamw") else None, "history": history, "seconds": time.time() - t0}
    with open(args.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(f"RESULT {args.optimizer}/{args.arm} lambda={args.fixed_lambda} final val={out['final_val_loss']:.4f} train={out['final_train_loss']:.4f} " + (("log10 lambda " + " ".join(f"{g}:{x:+.2f}" for g, x in zip(groups, out["final_log10_lambda"]))) if out["final_log10_lambda"] else ""), flush=True)


if __name__ == "__main__":
    main()
