"""P1: the minibatch second-moment identity for Shampoo's Kronecker factors, and where Shampoo sits between
K-FAC (per-example Fisher factors) and Muon (orthogonalised mean gradient).

For a weight matrix W (o x i) with per-sequence gradient matrices G_s and minibatch gradient G_B (mean of m i.i.d. G_s):
    E[G_B G_B^T] = (1/m) (F_L - Gbar Gbar^T) + Gbar Gbar^T,   F_L = E_s[G_s G_s^T],   Gbar = E_s[G_s]
and the same on the right.  Shampoo's accumulators L, R are EMAs of G_B G_B^T and G_B^T G_B.  Two limits:
    m << B (noise-dominated): L ~ F_L / m, R ~ F_R / m   -> Kronecker-factored empirical-Fisher preconditioner
    m >> B (signal-dominated): L ~ Gbar Gbar^T, R ~ Gbar^T Gbar -> L^{-1/4} Gbar R^{-1/4} = U V^T  (Muon)
We train the tiny byte-level Transformer with a minimal Shampoo (EMA factors, inverse fourth roots, Adam-norm grafting,
AdamW for 1-D parameters) and at checkpoints compare, per 2-D layer:
  (a) the identity: predicted E[G_B G_B^T] vs a direct average over K fresh minibatches;
  (b) the regime of the accumulators: signal share, implied and probe noise scales, effective ranks;
  (c) update directions from the probe mean gradient Gbar: Shampoo vs Muon (polar factor) vs eF-Shampoo
      (same exponents, factors from per-example gradients) vs the signal-only factors.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parent if (HERE.parent / "language_model_experiments").exists() else Path.cwd()
sys.path.insert(0, str(REPO))
from lm_data_ext import load_lm_datasets  # noqa: E402
from language_model_experiments.models import build_model  # noqa: E402
from lm_lr_decay import lr_at  # noqa: E402
from lm_probe_size import group_of, sample_windows  # noqa: E402


def inv_root(M: torch.Tensor, power: float, eps_rel: float) -> torch.Tensor:
    """(M + eps I)^(-power) for symmetric PSD M via eigh; eps relative to the largest eigenvalue."""
    M = 0.5 * (M + M.T).double()
    try:
        lam, Q = torch.linalg.eigh(M)
    except torch.linalg.LinAlgError:  # GPU solver fails on many repeated (zero) eigenvalues, e.g. beta2 = 0 factors: use LAPACK
        lam, Q = torch.linalg.eigh(M.cpu())
        lam, Q = lam.to(M.device), Q.to(M.device)
    eps = eps_rel * float(lam.max().clamp_min(1e-30)) + 1e-30
    return (Q * (lam.clamp_min(0) + eps).pow(-power)) @ Q.T


def polar(G: torch.Tensor) -> torch.Tensor:
    G = G.double()
    if not torch.isfinite(G).all():
        raise FloatingPointError("non-finite gradient in polar()")
    try:
        U, _, Vh = torch.linalg.svd(G, full_matrices=False)
    except torch.linalg.LinAlgError:  # GPU solver fails on repeated zero singular values: use LAPACK
        U, _, Vh = torch.linalg.svd(G.cpu(), full_matrices=False)
        U, Vh = U.to(G.device), Vh.to(G.device)
    return U @ Vh


def fcos(A: torch.Tensor, B: torch.Tensor) -> float:
    return float((A.double() * B.double()).sum() / (A.double().norm() * B.double().norm()).clamp_min(1e-30))


def erank(M: torch.Tensor) -> float:
    lam = torch.linalg.eigvalsh(0.5 * (M + M.T).double()).clamp_min(0)
    p = lam / lam.sum().clamp_min(1e-30)
    return float(torch.exp(-(p * (p + 1e-300).log()).sum()))


class Shampoo:
    """Minimal Shampoo for 2-D parameters: EMA Kronecker factors, inverse fourth roots, momentum on the raw gradient,
    Adam-norm grafting per layer, decoupled weight decay. 1-D parameters use AdamW."""

    def __init__(self, named_params, lr, b1, b2, eps, wd, precond_every, eps_rel, dev, b2_graft=None):
        self.lr, self.b1, self.b2, self.eps, self.wd, self.every, self.eps_rel = lr, b1, b2, eps, wd, precond_every, eps_rel
        self.b2g = b2 if b2_graft is None else b2_graft  # second-moment rate of the grafting Adam (default: same as the factors)
        self.params = list(named_params)
        self.state = {}
        for n, p in self.params:
            st = {"m": torch.zeros_like(p), "v": torch.zeros_like(p)}
            if p.dim() == 2:
                o, i = p.shape
                st["L"] = torch.zeros(o, o, device=dev)
                st["R"] = torch.zeros(i, i, device=dev)
                st["Lp"] = torch.eye(o, device=dev, dtype=torch.float64)
                st["Rp"] = torch.eye(i, device=dev, dtype=torch.float64)
            self.state[n] = st
        self.t = 0

    @torch.no_grad()
    def step(self, lr: float) -> None:
        self.t += 1
        bc1, bc2, bc2g = 1 - self.b1**self.t, 1 - self.b2**self.t, 1 - self.b2g**self.t
        for n, p in self.params:
            g = p.grad
            if g is None:
                continue
            st = self.state[n]
            st["m"].mul_(self.b1).add_(g, alpha=1 - self.b1)
            st["v"].mul_(self.b2g).addcmul_(g, g, value=1 - self.b2g)
            adam = (st["m"] / bc1) / ((st["v"] / bc2g).sqrt() + self.eps)
            if p.dim() == 2:
                st["L"].mul_(self.b2).add_(g @ g.T, alpha=1 - self.b2)
                st["R"].mul_(self.b2).add_(g.T @ g, alpha=1 - self.b2)
                if self.t % self.every == 0 or self.t == 1:
                    st["Lp"] = inv_root(st["L"] / bc2, 0.25, self.eps_rel)
                    st["Rp"] = inv_root(st["R"] / bc2, 0.25, self.eps_rel)
                upd = (st["Lp"] @ (st["m"] / bc1).double() @ st["Rp"]).float()
                upd.mul_(adam.norm() / upd.norm().clamp_min(1e-30))  # Adam-norm grafting
            else:
                upd = adam
            p.mul_(1 - lr * self.wd).add_(upd, alpha=-lr)

    def factors(self, n: str) -> tuple[torch.Tensor, torch.Tensor]:
        bc2 = 1 - self.b2**self.t
        return self.state[n]["L"] / bc2, self.state[n]["R"] / bc2


def per_seq_factor_sums(model, params, names, shapes, tokens, R, n, gen, chunk, dev):
    """Per-sequence gradient matrices G_s for every 2-D parameter: sums of G_s G_s^T, G_s^T G_s and G_s."""

    def seq_loss(p, xs, ys):
        return F.cross_entropy(functional_call(model, p, (xs.unsqueeze(0),))[0], ys)

    per_seq = vmap(grad(seq_loss), in_dims=(None, 0, 0), chunk_size=chunk)
    acc = {k: {"L": torch.zeros(shapes[k][0], shapes[k][0], device=dev, dtype=torch.float64),
               "R": torch.zeros(shapes[k][1], shapes[k][1], device=dev, dtype=torch.float64),
               "G": torch.zeros(*shapes[k], device=dev, dtype=torch.float64)} for k in names}
    x, y = sample_windows(tokens, n, R, gen)
    x, y = x.to(dev), y.to(dev)
    for i in range(0, n, chunk):
        g = per_seq(params, x[i : i + chunk], y[i : i + chunk])
        for k in names:
            Gk = g[k].double()  # [b, o, i]
            acc[k]["L"] += torch.einsum("boi,bpi->op", Gk, Gk)
            acc[k]["R"] += torch.einsum("boi,boj->ij", Gk, Gk)
            acc[k]["G"] += Gk.sum(0)
    return acc


def minibatch_factor_means(model, names, tokens, R, m, K, gen, dev):
    """Direct estimate of E[G_B G_B^T], E[G_B^T G_B] over K fresh minibatches of size m."""
    acc = {k: {"L": None, "R": None} for k in names}
    pdict = dict(model.named_parameters())
    for _ in range(K):
        x, y = sample_windows(tokens, m, R, gen)
        model.zero_grad(set_to_none=True)
        logits = model(x.to(dev))
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.to(dev).reshape(-1)).backward()
        for k in names:
            G = pdict[k].grad.double()
            L, Rr = G @ G.T, G.T @ G
            acc[k]["L"] = L if acc[k]["L"] is None else acc[k]["L"] + L
            acc[k]["R"] = Rr if acc[k]["R"] is None else acc[k]["R"] + Rr
    model.zero_grad(set_to_none=True)
    return {k: {"L": v["L"] / K, "R": v["R"] / K} for k, v in acc.items()}


def split_half_direct(model, names, tokens, R, m, K, gen, dev):
    """Two independent direct estimates (K/2 batches each) and their pooled mean, to measure the estimator noise floor."""
    A = minibatch_factor_means(model, names, tokens, R, m, K // 2, gen, dev)
    B = minibatch_factor_means(model, names, tokens, R, m, K // 2, gen, dev)
    pooled = {k: {"L": 0.5 * (A[k]["L"] + B[k]["L"]), "R": 0.5 * (A[k]["R"] + B[k]["R"])} for k in names}
    return A, B, pooled


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wikitext103")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--batches", type=int, nargs="+", default=[32, 512])
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--graft_beta2", type=float, default=None, help="beta2 of the grafting Adam (default: --beta2)")
    ap.add_argument("--beta1", type=float, default=0.9, help="momentum (0 = none; for the single-batch limit control)")
    ap.add_argument("--schedule", default="constant")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--decay_steps", type=int, default=1000)
    ap.add_argument("--warmup_steps", type=int, default=0)
    ap.add_argument("--ckpts", type=int, nargs="+", default=[1000, 2000, 4000])
    ap.add_argument("--probe_n", type=int, default=2048)
    ap.add_argument("--direct_K", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--precond_every", type=int, default=5)
    ap.add_argument("--eps_rel", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="probes/results/lm_shampoo_probe.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    R = args.context
    train, val, _, tok = load_lm_datasets(args.dataset, "./data", R)
    tokens = train.tokens
    for m in args.batches:
        torch.manual_seed(args.seed)
        gen = torch.Generator().manual_seed(args.seed)
        model = build_model("tiny_transformer", tok.vocab_size, R, args.n_layers, args.n_heads, args.d_model, 0.0).to(dev)
        model.train()
        opt = Shampoo(model.named_parameters(), args.lr, args.beta1, args.beta2, 1e-8, args.weight_decay, args.precond_every, args.eps_rel, dev, b2_graft=args.graft_beta2)
        names2d = [n for n, p in model.named_parameters() if p.dim() == 2]
        shapes = {n: tuple(p.shape) for n, p in model.named_parameters() if p.dim() == 2}
        t0 = time.time()
        for step in range(1, args.steps + 1):
            lr = lr_at(step, args.steps, args.schedule, args.decay_steps, args.lr, args.warmup_steps)
            x, y = sample_windows(tokens, m, R, gen)
            model.zero_grad(set_to_none=True)
            logits = model(x.to(dev))
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.to(dev).reshape(-1))
            loss.backward()
            opt.step(lr)
            if step % 500 == 0:
                print(f"m={m} step={step} loss={loss.item():.3f} t={time.time() - t0:.0f}s", flush=True)
            if step in args.ckpts:
                params = {k: v.detach() for k, v in model.named_parameters()}
                with torch.no_grad():
                    xv, yv = sample_windows(val.tokens, 256, R, gen)
                    lv = model(xv.to(dev))
                    val_loss = float(F.cross_entropy(lv.reshape(-1, lv.size(-1)), yv.to(dev).reshape(-1)))
                acc = per_seq_factor_sums(model, params, names2d, shapes, tokens, R, args.probe_n, gen, args.chunk, dev)
                direct_A, direct_B, direct = split_half_direct(model, names2d, tokens, R, m, args.direct_K, gen, dev)
                n = args.probe_n
                layers = {}
                agg = {"identity_cos": [], "identity_ratio": [], "signal_share": [], "cos_sh_muon": [], "cos_sh_ef": [], "cos_sh_sig": [], "cos_ef_muon": [], "B_probe": [], "B_v": []}
                for k in names2d:
                    F_L, F_R, Gbar = acc[k]["L"] / n, acc[k]["R"] / n, acc[k]["G"] / n
                    GG_L = (n * Gbar @ Gbar.T - F_L) / (n - 1)  # unbiased Gbar Gbar^T
                    GG_R = (n * Gbar.T @ Gbar - F_R) / (n - 1)
                    tgt_L = (F_L - GG_L) / m + GG_L
                    tgt_R = (F_R - GG_R) / m + GG_R
                    L_hat, R_hat = opt.factors(k)
                    L_hat, R_hat = L_hat.double(), R_hat.double()
                    sig_share = float(GG_L.trace() / tgt_L.trace().clamp_min(1e-30))
                    B_probe = float((F_L - GG_L).trace() / GG_L.trace().clamp_min(1e-30))
                    ratio_v = float(L_hat.trace() * m / F_L.trace().clamp_min(1e-30))
                    B_v = (m - 1) / (ratio_v - 1) if ratio_v > 1.02 else float("inf")
                    # update directions from the probe mean gradient
                    U_sh = opt.state[k]["Lp"] @ Gbar @ opt.state[k]["Rp"]
                    U_muon = polar(Gbar)
                    U_ef = inv_root(F_L, 0.25, args.eps_rel) @ Gbar @ inv_root(F_R, 0.25, args.eps_rel)
                    U_sig = inv_root(GG_L, 0.25, args.eps_rel) @ Gbar @ inv_root(GG_R, 0.25, args.eps_rel)
                    # Repair (review findings 5 and 6). (a) The ACTUAL update: the cached preconditioner applied to the
                    # optimizer's bias-corrected momentum, against the whitening and the polar factor of that same momentum.
                    bc1 = 1 - args.beta1**step if args.beta1 > 0 else 1.0
                    mom = opt.state[k]["m"].double() / bc1
                    iFL, iFR = inv_root(F_L, 0.25, args.eps_rel), inv_root(F_R, 0.25, args.eps_rel)
                    U_act = opt.state[k]["Lp"] @ mom @ opt.state[k]["Rp"]
                    W_mom, P_mom = iFL @ mom @ iFR, polar(mom)
                    # (b) Frozen-weights control: factors averaged over direct_K fresh minibatches at the CURRENT weights
                    # (no trajectory, so no rotation), and the exact identity target at these weights.
                    iLd, iRd = inv_root(direct[k]["L"], 0.25, args.eps_rel), inv_root(direct[k]["R"], 0.25, args.eps_rel)
                    iLt, iRt = inv_root(tgt_L, 0.25, args.eps_rel), inv_root(tgt_R, 0.25, args.eps_rel)
                    U_fz, U_tgt = iLd @ Gbar @ iRd, iLt @ Gbar @ iRt
                    U_fz_mom = iLd @ mom @ iRd
                    # per-direction signal vs noise along the eigenvectors of Gbar Gbar^T (descending)
                    lam_s, Us = torch.linalg.eigh(0.5 * (GG_L + GG_L.T))
                    order = torch.argsort(lam_s, descending=True)
                    Us, lam_s = Us[:, order], lam_s[order].clamp_min(0)
                    noise_dir = torch.einsum("ij,jk,ki->i", Us.T, (F_L - GG_L) / m, Us).clamp_min(0)
                    sig_dom = (lam_s > noise_dir)
                    rec = {
                        "shape": shapes[k],
                        "n_signal_dominated_dirs": int(sig_dom.sum()), "signal_mass_in_dominated_dirs": float(lam_s[sig_dom].sum() / lam_s.sum().clamp_min(1e-30)),
                        "top_dir_signal_over_noise": float(lam_s[0] / noise_dir[0].clamp_min(1e-30)),
                        "identity_cos_L": fcos(direct[k]["L"], tgt_L), "identity_log10_ratio_L": math.log10(float(direct[k]["L"].norm() / tgt_L.norm())),
                        "identity_cos_R": fcos(direct[k]["R"], tgt_R), "identity_log10_ratio_R": math.log10(float(direct[k]["R"].norm() / tgt_R.norm())),
                        "direct_halves_cos_L": fcos(direct_A[k]["L"], direct_B[k]["L"]), "direct_halves_cos_R": fcos(direct_A[k]["R"], direct_B[k]["R"]),
                        "identity_cos_corrected_L": fcos(direct[k]["L"], tgt_L) / math.sqrt(max(0.5 * (1 + fcos(direct_A[k]["L"], direct_B[k]["L"])), 1e-12)),
                        "identity_cos_corrected_R": fcos(direct[k]["R"], tgt_R) / math.sqrt(max(0.5 * (1 + fcos(direct_A[k]["R"], direct_B[k]["R"])), 1e-12)),
                        "signal_share_L": sig_share, "B_probe_L": B_probe, "B_v_L": B_v, "log10_Lm_over_FL": math.log10(max(ratio_v, 1e-30)),
                        "cos_Lhat_target": fcos(L_hat, tgt_L), "cos_Lhat_FL": fcos(L_hat, F_L), "cos_Lhat_GG": fcos(L_hat, GG_L),
                        "erank_Lhat": erank(L_hat), "erank_FL": erank(F_L), "erank_GG": erank(GG_L), "erank_target": erank(tgt_L),
                        "cos_sh_muon": fcos(U_sh, U_muon), "cos_sh_ef": fcos(U_sh, U_ef), "cos_sh_sig": fcos(U_sh, U_sig), "cos_ef_muon": fcos(U_ef, U_muon),
                        "cos_sh_grad": fcos(U_sh, Gbar), "cos_muon_grad": fcos(U_muon, Gbar),
                        "act_cos_whiten_mom": fcos(U_act, W_mom), "act_cos_polar_mom": fcos(U_act, P_mom), "act_cos_polar_gbar": fcos(U_act, U_muon),
                        "act_cos_whiten_gbar": fcos(U_act, U_ef), "cos_whiten_polar_mom": fcos(W_mom, P_mom), "cos_mom_gbar": fcos(mom, Gbar),
                        "fz_cos_ef": fcos(U_fz, U_ef), "fz_cos_muon": fcos(U_fz, U_muon), "fz_cos_sh": fcos(U_fz, U_sh),
                        "tgt_cos_ef": fcos(U_tgt, U_ef), "tgt_cos_muon": fcos(U_tgt, U_muon), "tgt_cos_sh": fcos(U_tgt, U_sh),
                        "fz_mom_cos_whiten_mom": fcos(U_fz_mom, W_mom), "fz_mom_cos_polar_mom": fcos(U_fz_mom, P_mom), "fz_mom_cos_act": fcos(U_fz_mom, U_act),
                        "erank_Ldirect": erank(direct[k]["L"]),
                    }
                    layers[k] = rec
                    agg["identity_cos"].append(min(rec["identity_cos_L"], rec["identity_cos_R"]))
                    agg.setdefault("identity_cos_corrected", []).append(min(rec["identity_cos_corrected_L"], rec["identity_cos_corrected_R"]))
                    agg.setdefault("direct_halves_cos", []).append(min(rec["direct_halves_cos_L"], rec["direct_halves_cos_R"]))
                    agg["identity_ratio"].append(max(abs(rec["identity_log10_ratio_L"]), abs(rec["identity_log10_ratio_R"])))
                    agg["signal_share"].append(rec["signal_share_L"])
                    agg["B_probe"].append(rec["B_probe_L"])
                    agg["B_v"].append(min(rec["B_v_L"], 1e9))
                    for key in ("cos_sh_muon", "cos_sh_ef", "cos_sh_sig", "cos_ef_muon", "act_cos_whiten_mom", "act_cos_polar_mom", "act_cos_polar_gbar",
                                "fz_cos_ef", "fz_cos_muon", "fz_cos_sh", "tgt_cos_ef", "tgt_cos_muon", "fz_mom_cos_whiten_mom", "fz_mom_cos_polar_mom"):
                        agg.setdefault(key, []).append(rec[key])
                summary = {key: sum(v) / len(v) for key, v in agg.items()}
                summary["identity_cos_min"] = min(agg["identity_cos"])
                summary["identity_cos_corrected_min"] = min(agg["identity_cos_corrected"])
                summary["direct_halves_cos_min"] = min(agg["direct_halves_cos"])
                summary["identity_ratio_maxabs"] = max(abs(v) for v in agg["identity_ratio"])
                out = {"m": m, "beta2": args.beta2, "graft_beta2": args.graft_beta2, "beta1": args.beta1, "seed": args.seed, "args": vars(args), "schedule": args.schedule, "lr": args.lr, "step": step, "val_loss": val_loss, "seconds": time.time() - t0,
                       "summary": summary, "layers": layers}
                with open(args.out, "a") as fh:
                    fh.write(json.dumps(out) + "\n")
                print(f"RESULT m={m} step={step} val={val_loss:.3f} identity cos(min)={summary['identity_cos_min']:.3f} corrected(min)={summary['identity_cos_corrected_min']:.3f} halves(min)={summary['direct_halves_cos_min']:.3f} |ratio|max={summary['identity_ratio_maxabs']:.2f} "
                      f"signal_share={summary['signal_share']:.2f} cos(sh,muon)={summary['cos_sh_muon']:.2f} cos(sh,eF)={summary['cos_sh_ef']:.2f} "
                      f"cos(sh,sig)={summary['cos_sh_sig']:.2f} cos(eF,muon)={summary['cos_ef_muon']:.2f}", flush=True)
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
