"""T8-conv: decoupled weight decay as a sqrt(v)-scaled prior on the CIFAR-10 convnets (sum-over-images units).

Adam + decoupled decay lambda_g (AdamW) <=> coupled prior precision Lambda_i = lambda_g N (sqrt(v_hat_i) + eps).
Evidence per group: -1/2 lambda_g sum c_i theta_i^2 + 1/2 P_g log lambda_g - 1/2 sum log(H_i + lambda_g c_i),
c_i = N (sqrt(v_hat_i)+eps), H_i = N F_i (probe) or N m v_hat_i (accumulator). Arms: fixed lambda, none, adamw_free, adamw_probe.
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
from cifar_marglik_closed import group_of, probe_diag  # noqa: E402
from cifar_models import build_convnet  # noqa: E402
from cifar_shampoo_probe import ConvShampoo, load_cifar, mat  # noqa: E402
from lm_optimizers_compare import Muon, newton_schulz  # noqa: E402
from lm_marglik_adamw import AdamWLaplace  # noqa: E402


class ConvMuon(Muon):
    """Muon over the matrix view of every weight with >= 2 dims (orthogonalised momentum, Adam-norm grafting); biases Adam."""

    @torch.no_grad()
    def step(self, lr: float) -> None:
        self.t += 1
        bc1, bc2 = 1 - self.b1**self.t, 1 - self.b2**self.t
        for n, p in self.params:
            g = p.grad
            if g is None:
                continue
            st = self.state[n]
            st["m"].mul_(self.b1).add_(g, alpha=1 - self.b1)
            st["v"].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            adam = (st["m"] / bc1) / ((st["v"] / bc2).sqrt() + self.eps)
            if p.dim() >= 2:
                upd = newton_schulz(mat(st["m"] / bc1)).reshape(p.shape)
                upd = upd * (adam.norm() / upd.norm().clamp_min(1e-30))
            else:
                upd = adam
            p.add_(upd, alpha=-lr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=4096)
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--arm", default="adamw_free", choices=["adamw_free", "adamw_probe", "fixed", "none"])
    ap.add_argument("--fixed_lambda", type=float, default=None)
    ap.add_argument("--model", default="plain", choices=["plain", "ln", "fixup"])
    ap.add_argument("--optimizer", default="adam", choices=["adam", "shampoo", "muon"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--burnin", type=int, default=500)
    ap.add_argument("--update_every", type=int, default=500)
    ap.add_argument("--hyper_steps", type=int, default=50)
    ap.add_argument("--hyper_lr", type=float, default=0.1)
    ap.add_argument("--init_lambda", type=float, default=1.0)
    ap.add_argument("--freeze_c", action="store_true", help="fix the sqrt(v) prior scale c_i at the first hyper-update (static sqrt(v) prior)")
    ap.add_argument("--probe_n", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="probes/results/cifar_marglik_adamw.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    (Xall, Yall), _ = load_cifar(dev)
    dgen = torch.Generator().manual_seed(1234)
    perm = torch.randperm(Xall.size(0), generator=dgen).to(dev)
    xv, yv = Xall[perm[:5000]], Yall[perm[:5000]]
    xs, ys = Xall[perm[5000 : 5000 + args.n_train]], Yall[perm[5000 : 5000 + args.n_train]]
    N = args.n_train

    def mean_loss(model, X, Y) -> float:
        with torch.no_grad():
            return sum(float(F.cross_entropy(model(X[i : i + 500]), Y[i : i + 500], reduction="sum")) for i in range(0, X.size(0), 500)) / X.size(0)

    def accuracy(model, X, Y) -> float:
        with torch.no_grad():
            return sum(float((model(X[i : i + 500]).argmax(1) == Y[i : i + 500]).sum()) for i in range(0, X.size(0), 500)) / X.size(0)

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    model = build_convnet(args.model, args.width).to(dev)
    model.train()
    names = [n for n, _ in model.named_parameters()]
    groups = sorted({group_of(n) for n in names})
    gid = {g: i for i, g in enumerate(groups)}
    param_group = [gid[group_of(n)] for n in names]
    lam0 = args.fixed_lambda if args.arm == "fixed" else (0.0 if args.arm == "none" else args.init_lambda)
    pgs = [{"params": [p for n, p in model.named_parameters() if group_of(n) == g], "weight_decay": lam0} for g in groups]
    if args.optimizer == "adam":
        opt = torch.optim.AdamW(pgs, lr=args.lr, betas=(0.9, args.beta2), eps=args.eps)
    elif args.optimizer == "shampoo":
        opt = ConvShampoo(model.named_parameters(), args.lr, 0.9, args.beta2, args.eps, 0.0, 5, 1e-6, dev)
    else:
        opt = ConvMuon(model.named_parameters(), 0.9, args.beta2, args.eps, 0.0)
    lam_vec = [lam0] * len(groups)
    log_lam = torch.full((len(groups),), math.log(max(lam0, 1e-30)), dtype=torch.float64, device=dev)
    history = []
    c_frozen = None
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N, (args.m,), generator=gen).to(dev)
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(xs[idx]), ys[idx]).backward()
        if args.optimizer == "adam":
            opt.step()
        else:
            opt.step(args.lr)
            with torch.no_grad():
                for i, p in enumerate(model.parameters()):
                    p.mul_(1 - args.lr * lam_vec[param_group[i]])
        if step % args.update_every == 0:
            rec = {"step": step, "val_loss": mean_loss(model, xv, yv), "val_acc": accuracy(model, xv, yv), "train_loss_full": mean_loss(model, xs, ys)}
            if args.arm in ("adamw_free", "adamw_probe") and step >= args.burnin:
                bc2 = 1 - args.beta2**step
                if args.optimizer == "adam":
                    v = torch.cat([(opt.state[p]["exp_avg_sq"] / bc2).flatten() for p in model.parameters()]).double()
                else:
                    v = torch.cat([(opt.state[n]["v"] / bc2).flatten() for n, _ in model.named_parameters()]).double()
                c_now = N * (v.sqrt() + args.eps)
                c = c_frozen if (args.freeze_c and c_frozen is not None) else c_now
                if args.freeze_c and c_frozen is None:
                    c_frozen = c_now.clone()
                if args.arm == "adamw_probe":
                    params = {k: t.detach() for k, t in model.named_parameters()}
                    H = N * probe_diag(model, params, names, xs, ys, args.probe_n, gen, args.chunk, dev, sampled=False).double()
                else:
                    H = N * args.m * v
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
                print(f"{args.arm} step={step} val={rec['val_loss']:.4f} acc={rec['val_acc']:.3f} log10 lambda=" + " ".join(f"{g}:{x:+.2f}" for g, x in zip(groups, rec["log10_lambda"])), flush=True)
            else:
                print(f"{args.arm} step={step} val={rec['val_loss']:.4f} acc={rec['val_acc']:.3f} train={rec['train_loss_full']:.4f}", flush=True)
            history.append(rec)
    out = {"dataset": "cifar10", "model": f"{args.model}{args.width}", "optimizer": args.optimizer, "arm": args.arm + ("_freezec" if args.freeze_c else ""), "fixed_lambda": args.fixed_lambda, "N": N, "m": args.m, "steps": args.steps, "groups": groups, "seed": args.seed,
           "final_val_loss": mean_loss(model, xv, yv), "final_val_acc": accuracy(model, xv, yv), "final_train_loss": mean_loss(model, xs, ys),
           "final_log10_lambda": (log_lam / math.log(10)).tolist() if args.arm.startswith("adamw") else None, "history": history, "seconds": time.time() - t0}
    with open(args.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(f"RESULT {args.model}/{args.optimizer}/{args.arm} lambda={args.fixed_lambda} final val={out['final_val_loss']:.4f} acc={out['final_val_acc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
