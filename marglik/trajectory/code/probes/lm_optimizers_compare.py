"""P2: does the regime (noise- vs signal-dominated factors) matter for optimisation?

Methods on the tiny byte-level Transformer (2-D parameters preconditioned, 1-D parameters AdamW, Adam-norm grafting
so that one learning-rate grid serves all):
  adamw      AdamW
  shampoo    minimal Shampoo: EMA of minibatch factors G_B G_B^T, G_B^T G_B; inverse fourth roots
  muon       orthogonalised momentum (Newton-Schulz polar factor), no accumulation
  ef_shampoo Shampoo whose factors are EMAs of PER-EXAMPLE factor sums (1/s) sum_i G_i G_i^T from s = 32 sequences of
             each batch, i.e. Kronecker empirical-Fisher factors without the batch-size dependence
Grid: m in {32, 512}, lr in {3e-4, 1e-3, 1e-4}, 4000 steps, cosine decay to zero over the last 1000 steps.
Metric: final validation loss on 1024 windows. One seed first.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parent if (HERE.parent / "language_model_experiments").exists() else Path.cwd()
sys.path.insert(0, str(REPO))
from language_model_experiments.data import load_lm_datasets  # noqa: E402
from language_model_experiments.models import build_model  # noqa: E402
from lm_lr_decay import lr_at  # noqa: E402
from lm_probe_size import sample_windows  # noqa: E402
from lm_shampoo_probe import Shampoo, inv_root  # noqa: E402


def newton_schulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Muon's quintic Newton-Schulz iteration for the polar factor of G (o x i)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.T if transposed else X


class Muon:
    def __init__(self, named_params, b1, b2, eps, wd):
        self.b1, self.b2, self.eps, self.wd = b1, b2, eps, wd
        self.params = list(named_params)
        self.state = {n: {"m": torch.zeros_like(p), "v": torch.zeros_like(p)} for n, p in self.params}
        self.t = 0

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
            if p.dim() == 2:
                upd = newton_schulz(st["m"] / bc1)
                upd = upd * (adam.norm() / upd.norm().clamp_min(1e-30))
            else:
                upd = adam
            p.mul_(1 - lr * self.wd).add_(upd, alpha=-lr)


class EFShampoo(Shampoo):
    """Shampoo with factors accumulated from per-example factor sums supplied by the caller (set_factor_inputs)."""

    def set_factor_inputs(self, per_example: dict) -> None:
        self.per_example = per_example  # name -> (sum_i G_i G_i^T / s, sum_i G_i^T G_i / s)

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
            if p.dim() == 2:
                FL, FR = self.per_example[n]
                st["L"].mul_(self.b2).add_(FL.float(), alpha=1 - self.b2)
                st["R"].mul_(self.b2).add_(FR.float(), alpha=1 - self.b2)
                if self.t % self.every == 0 or self.t == 1:
                    st["Lp"] = inv_root(st["L"] / bc2, 0.25, self.eps_rel)
                    st["Rp"] = inv_root(st["R"] / bc2, 0.25, self.eps_rel)
                upd = (st["Lp"] @ (st["m"] / bc1).double() @ st["Rp"]).float()
                upd.mul_(adam.norm() / upd.norm().clamp_min(1e-30))
            else:
                upd = adam
            p.mul_(1 - lr * self.wd).add_(upd, alpha=-lr)


def per_example_factors(model, names2d, x, y, chunk):
    params = {k: v.detach() for k, v in model.named_parameters()}

    def seq_loss(p, xs, ys):
        return F.cross_entropy(functional_call(model, p, (xs.unsqueeze(0),))[0], ys)

    g = vmap(grad(seq_loss), in_dims=(None, 0, 0), chunk_size=chunk)(params, x, y)
    s = x.size(0)
    return {k: (torch.einsum("boi,bpi->op", g[k], g[k]) / s, torch.einsum("boi,boj->ij", g[k], g[k]) / s) for k in names2d}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wikitext103")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--batches", type=int, nargs="+", default=[32, 512])
    ap.add_argument("--lrs", type=float, nargs="+", default=[3e-4, 1e-3, 1e-4])
    ap.add_argument("--methods", nargs="+", default=["adamw", "shampoo", "muon", "ef_shampoo"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--decay_steps", type=int, default=1000)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--ef_subsample", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--precond_every", type=int, default=5)
    ap.add_argument("--eps_rel", type=float, default=1e-6)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--val_windows", type=int, default=1024)
    ap.add_argument("--out", default="probes/results/lm_optimizers_compare.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    R = args.context
    train, val, _, tok = load_lm_datasets(args.dataset, "./data", R)
    tokens = train.tokens
    vgen = torch.Generator().manual_seed(999)
    xv, yv = sample_windows(val.tokens, args.val_windows, R, vgen)
    xv, yv = xv.to(dev), yv.to(dev)
    for lr0 in args.lrs:
        for m in args.batches:
            for method in args.methods:
                for seed in args.seeds:
                    torch.manual_seed(seed)
                    gen = torch.Generator().manual_seed(seed)
                    model = build_model("tiny_transformer", tok.vocab_size, R, 4, 4, 256, 0.0).to(dev)
                    model.train()
                    names2d = [n for n, p in model.named_parameters() if p.dim() == 2]
                    if method == "adamw":
                        opt = torch.optim.AdamW(model.parameters(), lr=lr0, betas=(0.9, args.beta2), eps=1e-8, weight_decay=args.weight_decay)
                    elif method == "shampoo":
                        opt = Shampoo(model.named_parameters(), lr0, 0.9, args.beta2, 1e-8, args.weight_decay, args.precond_every, args.eps_rel, dev)
                    elif method == "muon":
                        opt = Muon(model.named_parameters(), 0.9, args.beta2, 1e-8, args.weight_decay)
                    else:
                        opt = EFShampoo(model.named_parameters(), lr0, 0.9, args.beta2, 1e-8, args.weight_decay, args.precond_every, args.eps_rel, dev)
                    t0 = time.time()
                    diverged = False
                    for step in range(1, args.steps + 1):
                        lr = lr_at(step, args.steps, "cosine", args.decay_steps, lr0)
                        x, y = sample_windows(tokens, m, R, gen)
                        x, y = x.to(dev), y.to(dev)
                        if method == "ef_shampoo":
                            opt.set_factor_inputs(per_example_factors(model, names2d, x[: args.ef_subsample], y[: args.ef_subsample], args.chunk))
                        model.zero_grad(set_to_none=True)
                        logits = model(x)
                        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                        loss.backward()
                        if not torch.isfinite(loss):
                            diverged = True
                            break
                        if method == "adamw":
                            for grp in opt.param_groups:
                                grp["lr"] = lr
                            opt.step()
                        else:
                            opt.step(lr)
                        if step % 1000 == 0:
                            print(f"lr={lr0:g} m={m} {method} step={step} loss={loss.item():.3f} t={time.time() - t0:.0f}s", flush=True)
                    with torch.no_grad():
                        model.eval()
                        vl = 0.0
                        for i in range(0, args.val_windows, 256):
                            lv = model(xv[i : i + 256])
                            vl += float(F.cross_entropy(lv.reshape(-1, lv.size(-1)), yv[i : i + 256].reshape(-1), reduction="sum"))
                        val_loss = vl / (args.val_windows * R)
                    rec = {"method": method, "m": m, "lr": lr0, "seed": seed, "steps": args.steps, "val_loss": val_loss if not diverged else float("nan"),
                           "diverged": diverged, "seconds": time.time() - t0}
                    with open(args.out, "a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    print(f"RESULT lr={lr0:g} m={m} {method:10s} seed={seed} val={rec['val_loss']:.4f} diverged={diverged} t={rec['seconds']:.0f}s", flush=True)
                    del model, opt
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
