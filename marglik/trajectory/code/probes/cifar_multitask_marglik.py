"""M1: marginal-likelihood regularisation in a two-task convnet with unequal data (one branch overfits, the other does not).

Shared plain CIFAR-10 convnet trunk (width 64), head A: 10-class classification on N_A images, head B: 4-way rotation
prediction on a small N_B-image subset (every image with all 4 rotations; overfits). Per-step loss = mean CE_A(batch
m_A) + mean CE_B(batch m_B) (equal task weighting = task B tempered by N_A/N_B), plain Adam on the summed gradient.
Prior: delta_g/(2 N_A) ||theta_g||^2 per group (trunk, head_a, head_b), the objective being the total tempered
objective divided by N_A. Evidence curvature in the same units: H = N_A (m_A v_A + m_B v_B) with per-task Adam-style
EMAs v_A, v_B of the squared per-task minibatch gradients kept on the side ("pertask"), or H = N_A m_A v-hat of the
optimizer's shared accumulator of the summed gradient ("shared", control). Arms: none, fixed (global delta), fixed2
(delta_trunk = delta_head_a, delta_head_b separately), pertask, shared.

R8 adds --temp: per-task inverse softmax temperatures w_k (a tempered likelihood p(y|x)^w with its exact categorical
normalizer, i.e. logits scaled by w_k) learned from the evidence jointly with the precisions. The hyper-objective uses
the exact tempered NLL on cached probe logits and the curvature scaled by (w_k / w_k,ref)^2 per task (the eFIM of a
cross-entropy with logits scaled by w scales as w^2 to leading order); training then uses the new w_k in the task
losses, so the per-task accumulators follow it. With --temp and a fixed arm only the temperatures are learned.

R9 adds --task_b reg: head B predicts the rotation index as a real-valued target y = k - 1.5 under a Gaussian likelihood
with observation noise sigma^2 (a proper likelihood parameter: its normalizer penalizes large sigma by N log sigma).
--sigma_mode fixed keeps sigma^2 = --sigma2_init; evidence learns log sigma^2 every hyper-update from the Laplace evidence
(exact Gaussian NLL on cached predictions for all task-B examples, task-B eFIM curvature scaled by (sigma_ref^2/sigma^2)^2,
jointly with the precisions for the pertask arm); ml learns it from the training loss alone (the Kendall-style weight).

R11 adds --task_b angle: every task-B image is rotated by a continuous angle theta ~ U(-45, 45) degrees (bilinear
grid_sample, four random angles per image for the small subset, one per validation image), the target is theta/45 in
[-1, 1], and the observed label is the target plus Gaussian noise of standard deviation --noise_sigma (in target
units; 1 = 45 degrees), drawn once from the data generator so every arm sees the same noisy labels. --head_b mlp puts a
2-layer MLP (256 hidden) on the shared features for head B. Validation reports the Gaussian NLL against the noisy
labels at the arm's sigma^2, the RMSE against the clean angle, and the fraction within 10 degrees.

R12 adds --sigma_mode separate: training uses a fixed task weight (likelihood variance --sigma2_init, never updated), and
the evidence learns a separate predictive variance sigma^2_pred at every hyper-update (same objective as "evidence", with
the curvature reference at the training variance) that is NOT fed back into training. evaluate() then scores the same
weights under three predictive variances: the evidence's, the maximum-likelihood one (training residual variance,
closed form) and the oracle (validation residual variance), so calibration is compared at identical weights.

R13 adds --optimizer shampoo (ConvShampoo on the summed gradient, as in the single-task loops) and the arm kron_own:
per-task EMAs L_k, R_k of each task's minibatch gradient factors G_k G_k^T and G_k^T G_k for every >= 2-D weight, kept
beside the optimizer like the per-task diagonal accumulators. The evidence Kronecker-factorizes the union of the tasks
exactly as the single-task Kronecker evidence does one task: L = sum_k c_k m_k L_k, R = sum_k c_k m_k R_k (both exact
sums of per-task eFIM factors), block H = N_A (L kron R)/tr L; biases and 1-D parameters diagonal from the per-task
accumulators. c_B = (sigma_ref^2/sigma^2)^2 carries the learned predictive variance (--sigma_mode separate).

M2 adds Kronecker arms: "kfac" (empirical, true labels) and "kfac_mc" (labels sampled from the model). Per task k a
K-FAC probe gives (A_k, B_k) per layer (kfac.py); layers seen by both tasks use H = N_A mean_k(A_k) kron sum_k(B_k),
head layers their own task's N_A A_k kron B_k. --groups layer splits the trunk into one precision per conv layer.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cifar_models import build_convnet  # noqa: E402
from cifar_shampoo_probe import ConvShampoo, load_cifar, mat  # noqa: E402
from lm_marglik_closed_v4 import hyper_update  # noqa: E402
from kfac import KFAC, param_names_of_layer  # noqa: E402


class TwoHead(nn.Module):
    def __init__(self, width: int, out_b: int = 4, mlp_b: bool = False):
        super().__init__()
        self.trunk = build_convnet("plain", width)
        feat = self.trunk.fc.in_features
        self.trunk.fc = nn.Identity()
        self.head_a = nn.Linear(feat, 10)
        self.head_b = nn.Sequential(nn.Linear(feat, 256), nn.ReLU(), nn.Linear(256, out_b)) if mlp_b else nn.Linear(feat, out_b)

    def forward(self, x, head: str):
        h = self.trunk(x)
        return self.head_a(h) if head == "a" else self.head_b(h)


def rotate_batch(x: torch.Tensor, deg: torch.Tensor) -> torch.Tensor:
    """Rotate each image of x [n, C, H, W] by its own angle (degrees, counter-clockwise), bilinear, zero padding."""
    th = deg.to(x.device).float() * math.pi / 180
    c, s_ = torch.cos(th), torch.sin(th)
    mat = torch.stack([torch.stack([c, -s_, torch.zeros_like(c)], 1), torch.stack([s_, c, torch.zeros_like(c)], 1)], 1)
    grid = F.affine_grid(mat, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def gnll(f: torch.Tensor, y: torch.Tensor, s2) -> torch.Tensor:
    """Per-example Gaussian negative log-likelihood of targets y under predictions f (shape [n, 1]) with variance s2."""
    return 0.5 * torch.log(torch.as_tensor(2 * math.pi * s2, dtype=f.dtype, device=f.device)) + (f.squeeze(1) - y).pow(2) / (2 * s2)


def group_of(name: str, mode: str = "task") -> str:
    if name.startswith("head_a"):
        return "head_a"
    if name.startswith("head_b"):
        return "head_b"
    return name.split(".")[1] if mode == "layer" else "trunk"


def rot(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return torch.stack([torch.rot90(xi, int(ki), dims=(1, 2)) for xi, ki in zip(x, k)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_a", type=int, default=8192)
    ap.add_argument("--n_b", type=int, default=256)
    ap.add_argument("--m_a", type=int, default=64)
    ap.add_argument("--m_b", type=int, default=16)
    ap.add_argument("--arm", default="pertask", choices=["none", "fixed", "fixed2", "pertask", "shared", "kfac", "kfac_mc", "kron_own"])
    ap.add_argument("--optimizer", default="adam", choices=["adam", "shampoo"], help="R13: ConvShampoo on the summed gradient")
    ap.add_argument("--groups", default="task", choices=["task", "layer"], help="task: trunk/head_a/head_b; layer: one per trunk conv")
    ap.add_argument("--probe_n_a", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--noise_variants", action="store_true", help="R16: at the final hyper-update, score alternative task-B curvatures for sigma^2 at identical weights")
    ap.add_argument("--fixed_log10_delta", type=float, default=None)
    ap.add_argument("--fixed_log10_delta_b", type=float, default=None, help="fixed2: head_b precision (trunk and head_a use --fixed_log10_delta)")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--burnin", type=int, default=500)
    ap.add_argument("--update_every", type=int, default=500)
    ap.add_argument("--hyper_steps", type=int, default=50)
    ap.add_argument("--hyper_lr", type=float, default=0.1)
    ap.add_argument("--init_log10_delta", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", action="store_true", help="R8: learn per-task inverse temperatures w_A, w_B from the evidence (pertask, fixed, fixed2 arms)")
    ap.add_argument("--task_b", default="cls", choices=["cls", "reg", "angle"], help="R9: head B as 4-way classification or Gaussian regression of the rotation index; R11: continuous-angle regression")
    ap.add_argument("--noise_sigma", type=float, default=0.0, help="R11: standard deviation of the Gaussian label noise on the angle target (target units, 1 = 45 degrees)")
    ap.add_argument("--head_b", default="linear", choices=["linear", "mlp"], help="R11: head B architecture")
    ap.add_argument("--sigma_mode", default="fixed", choices=["fixed", "evidence", "ml", "separate"], help="R9 (reg): observation noise fixed, learned from the evidence, or from the training loss; R12: separate predictive variance")
    ap.add_argument("--sigma2_init", type=float, default=1.0)
    ap.add_argument("--out", default="probes/results/cifar_multitask_marglik.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    (Xall, Yall), _ = load_cifar(dev)
    dgen = torch.Generator().manual_seed(1234)
    perm = torch.randperm(Xall.size(0), generator=dgen).to(dev)
    xv, yv = Xall[perm[:5000]], Yall[perm[:5000]]
    kv = torch.randint(0, 4, (5000,), generator=dgen).to(dev)  # fixed rotation labels for validation of task B
    xva = xv
    xvb = rot(xv, kv)
    xa, ya = Xall[perm[5000 : 5000 + args.n_a]], Yall[perm[5000 : 5000 + args.n_a]]
    xb = Xall[perm[5000 + args.n_a : 5000 + args.n_a + args.n_b]]
    xb4 = torch.cat([torch.rot90(xb, k, dims=(2, 3)) for k in range(4)])  # all 4 rotations of the small subset
    kb4 = torch.cat([torch.full((args.n_b,), k, device=dev) for k in range(4)])
    N_A, N_B = args.n_a, xb4.size(0)
    if args.task_b == "angle":  # R11: continuous rotations and noisy angle labels, fixed by the data generator (same for every arm and seed)
        deg_tr = (torch.rand(N_B, generator=dgen) * 90 - 45)
        deg_val = (torch.rand(5000, generator=dgen) * 90 - 45)
        eps_tr, eps_val = torch.randn(N_B, generator=dgen), torch.randn(5000, generator=dgen)
        xb4 = rotate_batch(xb.repeat(4, 1, 1, 1), deg_tr)
        xvb = rotate_batch(xv, deg_val)
        ang_tr, ang_val = (deg_tr / 45).to(dev), (deg_val / 45).to(dev)  # clean targets in [-1, 1]
        yobs_tr, yobs_val = ang_tr + args.noise_sigma * eps_tr.to(dev), ang_val + args.noise_sigma * eps_val.to(dev)
    if args.temp and args.arm not in ("pertask", "fixed", "fixed2"):
        raise SystemExit("--temp supports the pertask, fixed and fixed2 arms")
    if args.arm == "kron_own" and args.sigma_mode not in ("fixed", "separate"):
        raise SystemExit("kron_own supports --sigma_mode fixed or separate")
    reg = args.task_b in ("reg", "angle")
    if (args.temp and reg) or (args.sigma_mode != "fixed" and not reg) or (args.sigma_mode in ("evidence", "separate") and args.arm not in ("pertask", "fixed", "fixed2", "kron_own", "kfac", "kfac_mc")):
        raise SystemExit("--sigma_mode needs --task_b reg (pertask, fixed, fixed2 arms); --temp is for classification")
    log_w = torch.zeros(2, dtype=torch.float64, device=dev)  # log inverse temperatures (w_A, w_B); stays 0 without --temp
    yb_tr, yb_val = (yobs_tr, yobs_val) if args.task_b == "angle" else (kb4.float() - 1.5, kv.float() - 1.5)  # regression targets (R9/R11)
    log_s2 = torch.tensor(math.log(args.sigma2_init), dtype=torch.float64, device=dev)
    log_s2_param = torch.tensor(math.log(args.sigma2_init), device=dev, requires_grad=True)  # --sigma_mode ml
    opt_s = torch.optim.Adam([log_s2_param], lr=args.lr) if args.sigma_mode == "ml" else None

    def evaluate(model):
        wa, wb = float(log_w[0].exp()), float(log_w[1].exp())  # the model's likelihood is the tempered softmax; raw = w 1
        model.eval()
        with torch.no_grad():
            la = sum(float(F.cross_entropy(wa * model(xva[i : i + 500], "a"), yv[i : i + 500], reduction="sum")) for i in range(0, 5000, 500)) / 5000
            aa = sum(float((model(xva[i : i + 500], "a").argmax(1) == yv[i : i + 500]).sum()) for i in range(0, 5000, 500)) / 5000
            if reg:
                s2 = float(log_s2.exp())
                fv = torch.cat([model(xvb[i : i + 500], "b") for i in range(0, 5000, 500)])
                ft = torch.cat([model(xb4[i : i + 500], "b") for i in range(0, N_B, 500)])
                lb = float(gnll(fv, yb_val, s2).mean())
                tb = float(gnll(ft, yb_tr, s2).mean())
                vres, tres = float((fv.squeeze(1) - yb_val).pow(2).mean()), float((ft.squeeze(1) - yb_tr).pow(2).mean())
                extra = {"val_resid_var_b": vres, "train_resid_var_b": tres, "sigma2": s2,
                         "val_nll_ev": float(gnll(fv, yb_val, s2).mean()), "val_nll_ml": float(gnll(fv, yb_val, max(tres, 1e-6)).mean()), "val_nll_oracle": float(gnll(fv, yb_val, vres).mean())}
                if args.task_b == "angle":
                    err = (fv.squeeze(1) - ang_val).abs()
                    ab = float((err < 10 / 45).float().mean())  # within 10 degrees of the clean angle
                    extra["val_rmse_clean_b"] = float(err.pow(2).mean().sqrt())
                    extra["train_rmse_clean_b"] = float((ft.squeeze(1) - ang_tr).pow(2).mean().sqrt())
                else:
                    ab = float(((fv.squeeze(1) + 1.5).round().clamp(0, 3) == kv).float().mean())
            else:
                lb = sum(float(F.cross_entropy(wb * model(xvb[i : i + 500], "b"), kv[i : i + 500], reduction="sum")) for i in range(0, 5000, 500)) / 5000
                ab = sum(float((model(xvb[i : i + 500], "b").argmax(1) == kv[i : i + 500]).sum()) for i in range(0, 5000, 500)) / 5000
                tb = sum(float(F.cross_entropy(wb * model(xb4[i : i + 500], "b"), kb4[i : i + 500], reduction="sum")) for i in range(0, N_B, 500)) / N_B
                extra = {}
            ta = sum(float(F.cross_entropy(wa * model(xa[i : i + 500], "a"), ya[i : i + 500], reduction="sum")) for i in range(0, 5000, 500)) / 5000
            out = {"val_loss_a": la, "val_acc_a": aa, "val_loss_b": lb, "val_acc_b": ab, "train_loss_b": tb, "train_loss_a": ta, **extra}
            if args.temp:
                out["val_loss_a_raw"] = sum(float(F.cross_entropy(model(xva[i : i + 500], "a"), yv[i : i + 500], reduction="sum")) for i in range(0, 5000, 500)) / 5000
                out["val_loss_b_raw"] = sum(float(F.cross_entropy(model(xvb[i : i + 500], "b"), kv[i : i + 500], reduction="sum")) for i in range(0, 5000, 500)) / 5000
        model.train()
        return out

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    model = TwoHead(args.width, 1 if reg else 4, mlp_b=args.head_b == "mlp").to(dev)
    model.train()
    named = list(model.named_parameters())
    names = [n for n, _ in named]
    groups = list(dict.fromkeys(group_of(n, args.groups) for n in names))
    gid = {g: i for i, g in enumerate(groups)}
    G = len(groups)
    param_group = [gid[group_of(n, args.groups)] for n in names]
    layer_params = param_names_of_layer(model)
    pgen = torch.Generator().manual_seed(10_000 + args.seed)  # probe draws, separate from the training batches
    gidx = torch.cat([torch.full((p.numel(),), param_group[i], dtype=torch.long) for i, (_, p) in enumerate(named)]).to(dev)
    if args.optimizer == "shampoo":
        opt = ConvShampoo(named, args.lr, 0.9, args.beta2, 1e-8, 0.0, 5, 1e-6, dev)
    else:
        opt = torch.optim.Adam([p for _, p in named], lr=args.lr, betas=(0.9, args.beta2), eps=1e-8)
    names2d = [n for n, p in named if p.dim() >= 2]
    fac = {n: {k: torch.zeros(mat(p).shape[0] if k[0] == "L" else mat(p).shape[1], mat(p).shape[0] if k[0] == "L" else mat(p).shape[1], device=dev) for k in ("La", "Ra", "Lb", "Rb")} for n, p in named if p.dim() >= 2} if args.arm == "kron_own" else {}
    log_delta = torch.full((G,), args.init_log10_delta * math.log(10), dtype=torch.float64, device=dev)
    if args.arm in ("fixed", "fixed2"):
        log_delta.fill_(args.fixed_log10_delta * math.log(10))
        if args.arm == "fixed2":
            log_delta[gid["head_b"]] = args.fixed_log10_delta_b * math.log(10)
    active = args.arm != "none"
    v_a = [torch.zeros_like(p) for _, p in named]
    v_b = [torch.zeros_like(p) for _, p in named]

    class Obj:
        def __init__(self, H):
            theta = torch.cat([p.detach().flatten() for _, p in named]).double()
            self.H = H.double().clamp_min(0)
            self.th2 = torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, gidx, theta.pow(2))
            self.P = torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, gidx, torch.ones_like(theta))

        def logml(self, ld):
            d = ld.exp()
            return (-0.5 * d * self.th2 + 0.5 * self.P * ld).sum() - 0.5 * (self.H + d[gidx]).log().sum()

        def gamma_over_P(self, ld):
            d = ld.exp()
            return (torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, gidx, self.H / (self.H + d[gidx])) / self.P).tolist()

    s2_kfac = args.sigma2_init  # the variance the K-FAC probe of a regression head is computed at (R13)

    def task_kfac(head: str, X: torch.Tensor, Y: torch.Tensor, n: int, sampled: bool) -> dict:
        k = KFAC(model)
        idx = torch.arange(X.size(0), device=dev) if n >= X.size(0) else torch.randint(0, X.size(0), (n,), generator=pgen).to(dev)
        for i in range(0, idx.numel(), args.chunk):
            model.zero_grad(set_to_none=True)
            logits = model(X[idx[i : i + args.chunk]], head)
            if head == "b" and reg:  # Gaussian head: per-example NLL at the training variance (R13)
                yb_ = Y[idx[i : i + args.chunk]]
                if sampled:
                    yb_ = logits.detach().squeeze(1) + math.sqrt(s2_kfac) * torch.randn(logits.shape[0], generator=pgen).to(dev)
                gnll(logits, yb_, s2_kfac).sum().backward()
            else:
                if sampled:
                    with torch.no_grad():
                        y = torch.distributions.Categorical(logits=logits.detach()).sample()
                else:
                    y = Y[idx[i : i + args.chunk]]
                F.cross_entropy(logits, y, reduction="sum").backward()
            k.n += logits.shape[0]
        out = k.factors()
        k.remove()
        model.zero_grad(set_to_none=True)
        return out

    class KronObj:
        """Per layer (weight, bias) block H = N_A * A kron B (eigenvalues outer(lamB, lamA)); all parameters are covered."""

        def __init__(self, factors: dict):
            pdict = dict(model.named_parameters())
            self.th2 = torch.zeros(G, dtype=torch.float64, device=dev)
            self.P = torch.zeros(G, dtype=torch.float64, device=dev)
            self.pieces = []
            covered = 0
            for layer, (wn, bn) in layer_params.items():
                if layer not in factors:
                    continue
                A, B = factors[layer]
                g = gid[group_of(wn, args.groups)]
                for q in (wn, bn):
                    if q is not None:
                        self.th2[g] += float(pdict[q].detach().double().pow(2).sum())
                        self.P[g] += pdict[q].numel()
                        covered += pdict[q].numel()
                lamA = torch.linalg.eigvalsh(0.5 * (A + A.T)).clamp_min(0)
                lamB = torch.linalg.eigvalsh(0.5 * (B + B.T)).clamp_min(0)
                self.pieces.append((g, N_A * torch.outer(lamB, lamA).flatten()))
            assert covered == sum(p.numel() for p in model.parameters()), "K-FAC must cover every parameter"

        def logml(self, ld):
            d = ld.exp()
            val = (-0.5 * d * self.th2 + 0.5 * self.P * ld).sum()
            for g, h in self.pieces:
                val = val - 0.5 * (h + d[g]).log().sum()
            return val

        def gamma_over_P(self, ld):
            d = ld.exp()
            gam = torch.zeros_like(self.P)
            for g, h in self.pieces:
                gam[g] += (h / (h + d[g])).sum()
            return (gam / self.P).tolist()

    class TempObj:
        """R8: evidence in (log delta_g, log w_k). Exact tempered NLL on cached probe logits (task B tempered by N_A/N_B as in
        training), curvature sum_k (w_k / w_k,ref)^2 H_k with H_k = N_A m_k v_k from the per-task accumulators."""

        def __init__(self, H_a, H_b, za, ya_p, zb, yb_p, w_ref):
            theta = torch.cat([p.detach().flatten() for _, p in named]).double()
            self.H_a, self.H_b = H_a.double().clamp_min(0), H_b.double().clamp_min(0)
            self.za, self.ya, self.zb, self.yb, self.w_ref = za.double(), ya_p, zb.double(), yb_p, w_ref.double()
            self.th2 = torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, gidx, theta.pow(2))
            self.P = torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, gidx, torch.ones_like(theta))

        def H(self, lw):
            w = lw.exp() / self.w_ref
            return w[0] ** 2 * self.H_a + w[1] ** 2 * self.H_b

        def logml(self, ld, lw):
            w = lw.exp()
            nll = N_A * (F.cross_entropy(w[0] * self.za, self.ya) + F.cross_entropy(w[1] * self.zb, self.yb))
            d = ld.exp()
            return -nll + (-0.5 * d * self.th2 + 0.5 * self.P * ld).sum() - 0.5 * (self.H(lw) + d[gidx]).log().sum()

        def gamma_over_P(self, ld, lw):
            d, H = ld.exp(), self.H(lw)
            return (torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, gidx, H / (H + d[gidx])) / self.P).tolist()

    class SigmaObj:
        """R9: evidence in (log delta_g, log sigma^2) for the regression head. Exact Gaussian NLL on cached predictions of all
        task-B examples (tempered by N_A/N_B as in training); task-B eFIM curvature scaled by (sigma_ref^2 / sigma^2)^2."""

        def __init__(self, H_a, H_b, fb, yb, s2_ref: float, expo: int = 2, nscale: float = 1.0):
            theta = torch.cat([p.detach().flatten() for _, p in named]).double()
            self.H_a, self.H_b = H_a.double().clamp_min(0), H_b.double().clamp_min(0)
            self.fb, self.yb, self.s2_ref = fb.double(), yb.double(), s2_ref
            self.expo, self.nscale = expo, nscale  # R16: sigma-scaling of task B's curvature (2 eFIM, 1 GGN); task-B count factor
            self.th2 = torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, gidx, theta.pow(2))
            self.P = torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, gidx, torch.ones_like(theta))

        def H(self, ls2):
            return self.H_a + self.nscale * (self.s2_ref / ls2.exp()) ** self.expo * self.H_b

        def gamma_b(self, ld, ls2):
            """R16: task B's share of the effective number of parameters, tr{(H + Delta)^-1 c H_B}."""
            Hb = self.nscale * (self.s2_ref / ls2.exp()) ** self.expo * self.H_b
            return float((Hb / (self.H(ls2) + ld.exp()[gidx])).sum())

        def logml(self, ld, ls2):
            nll = self.nscale * N_A * gnll(self.fb, self.yb, ls2.exp()).mean()
            d = ld.exp()
            return -nll + (-0.5 * d * self.th2 + 0.5 * self.P * ld).sum() - 0.5 * (self.H(ls2) + d[gidx]).log().sum()

        def gamma_over_P(self, ld, ls2):
            d, H = ld.exp(), self.H(ls2)
            return (torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, gidx, H / (H + d[gidx])) / self.P).tolist()

    class KronOwnObj:
        """R13: evidence from per-task Shampoo-style factors (see the module docstring); diagonal pieces for 1-D parameters
        from the per-task accumulators; task B's curvature scaled by c_B = (s2_ref / sigma^2)^2 (Gaussian eFIM scaling).
        For a regression head the task-B NLL enters exactly (cached predictions); for classification it is a constant."""

        def __init__(self, bc2: float, fb, yb, s2_ref: float):
            theta = torch.cat([p.detach().flatten() for _, p in named]).double()
            self.th2 = torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, gidx, theta.pow(2))
            self.P = torch.zeros(G, dtype=torch.float64, device=dev).index_add_(0, gidx, torch.ones_like(theta))
            self.bc2, self.fb, self.yb, self.s2_ref = bc2, (fb.double() if fb is not None else None), (yb.double() if yb is not None else None), s2_ref
            self.diag_a = [N_A * args.m_a * v_a[i].double().flatten() / bc2 for i in range(len(named))]
            self.diag_b = [N_A * args.m_b * v_b[i].double().flatten() / bc2 for i in range(len(named))]

        def pieces(self, cb: float):
            out, covered = [], 0
            for i, (n_, p) in enumerate(named):
                g = param_group[i]
                if n_ in fac:
                    L = N_A * (args.m_a * fac[n_]["La"].double() + cb * args.m_b * fac[n_]["Lb"].double()) / self.bc2
                    R = (args.m_a * fac[n_]["Ra"].double() + cb * args.m_b * fac[n_]["Rb"].double()) / self.bc2
                    lamL = torch.linalg.eigvalsh(0.5 * (L + L.T)).clamp_min(0)
                    lamR = torch.linalg.eigvalsh(0.5 * (R + R.T)).clamp_min(0)
                    out.append((g, torch.outer(lamL, lamR).flatten() / float(L.trace().clamp_min(1e-30))))
                else:
                    out.append((g, (self.diag_a[i] + cb * self.diag_b[i]).clamp_min(0)))
                covered += p.numel()
            assert covered == int(self.P.sum())
            return out

        def logml(self, ld, ls2):
            cb = (self.s2_ref / ls2.exp()) ** 2
            d = ld.exp()
            val = (-0.5 * d * self.th2 + 0.5 * self.P * ld).sum()
            for g, h in self.pieces(cb):
                val = val - 0.5 * (h + d[g]).log().sum()
            if self.fb is not None:
                val = val - N_A * gnll(self.fb, self.yb, ls2.exp()).mean()
            return val

        def gamma_over_P(self, ld, ls2):
            d, cb = ld.exp(), (self.s2_ref / ls2.exp()) ** 2
            gam = torch.zeros(G, dtype=torch.float64, device=dev)
            for g, h in self.pieces(cb):
                gam[g] += (h / (h + d[g])).sum()
            return (gam / self.P).tolist()

    class KFACSigmaObj:
        """R13: per-task K-FAC probes (fa, fb) combined as in M2 (A averaged over the tasks present, B summed) with task B's
        B-factor scaled by c_B = (s2_ref / sigma^2)^2; exact task-B NLL on cached predictions for a regression head."""

        def __init__(self, fa: dict, fb: dict, fpred, yb, s2_ref: float):
            pdict = dict(model.named_parameters())
            self.fa, self.fb, self.fpred, self.yb, self.s2_ref = fa, fb, (fpred.double() if fpred is not None else None), (yb.double() if yb is not None else None), s2_ref
            self.expo = 2  # R16: 1 for a sampled-label (MC) Fisher, whose Gaussian scaling is sigma^-2
            self.th2 = torch.zeros(G, dtype=torch.float64, device=dev)
            self.P = torch.zeros(G, dtype=torch.float64, device=dev)
            self.layer_group = {}
            covered = 0
            for layer, (wn, bn) in layer_params.items():
                if layer not in fa and layer not in fb:
                    continue
                g = gid[group_of(wn, args.groups)]
                self.layer_group[layer] = g
                for q in (wn, bn):
                    if q is not None:
                        self.th2[g] += float(pdict[q].detach().double().pow(2).sum())
                        self.P[g] += pdict[q].numel()
                        covered += pdict[q].numel()
            assert covered == sum(p.numel() for p in model.parameters()), "K-FAC must cover every parameter"

        def pieces(self, cb: float):
            out = []
            for layer, g in self.layer_group.items():
                parts = [(1.0, self.fa[layer])] if layer in self.fa else []
                parts += [(cb, self.fb[layer])] if layer in self.fb else []
                A = sum(a for _, (a, _) in parts) / len(parts)
                B = sum(c * b for c, (_, b) in parts)
                lamA = torch.linalg.eigvalsh(0.5 * (A + A.T)).clamp_min(0)
                lamB = torch.linalg.eigvalsh(0.5 * (B + B.T)).clamp_min(0)
                out.append((g, N_A * torch.outer(lamB, lamA).flatten()))
            return out

        def logml(self, ld, ls2):
            cb = (self.s2_ref / ls2.exp()) ** self.expo
            d = ld.exp()
            val = (-0.5 * d * self.th2 + 0.5 * self.P * ld).sum()
            for g, h in self.pieces(cb):
                val = val - 0.5 * (h + d[g]).log().sum()
            if self.fpred is not None:
                val = val - N_A * gnll(self.fpred, self.yb, ls2.exp()).mean()
            return val

        def gamma_over_P(self, ld, ls2):
            d, cb = ld.exp(), (self.s2_ref / ls2.exp()) ** self.expo
            gam = torch.zeros(G, dtype=torch.float64, device=dev)
            for g, h in self.pieces(cb):
                gam[g] += (h / (h + d[g])).sum()
            return (gam / self.P).tolist()

    def sigma2_argmax(obj, ld) -> tuple[float, bool]:
        """R16: the evidence's sigma^2 at fixed weights and precisions: a 0.01-decade grid over [1e-5, 1e2], refined by
        golden-section search; also reports whether the maximum sits at the grid's edge."""
        grid = torch.arange(-500, 201, dtype=torch.float64, device=dev) * (0.01 * math.log(10))
        with torch.no_grad():
            k = int(torch.stack([obj.logml(ld, g) for g in grid]).argmax())

        def f(x: float) -> float:
            with torch.no_grad():
                return float(obj.logml(ld, torch.tensor(x, dtype=torch.float64, device=dev)))

        lo, hi = float(grid[max(k - 1, 0)]), float(grid[min(k + 1, grid.numel() - 1)])
        r = (math.sqrt(5) - 1) / 2
        for _ in range(40):
            c, d_ = hi - r * (hi - lo), lo + r * (hi - lo)
            if f(c) > f(d_):
                hi = d_
            else:
                lo = c
        return math.exp((lo + hi) / 2), k in (0, grid.numel() - 1)

    def probe_b(sampled: bool, s2_ref: float) -> torch.Tensor:
        """R16: N_A times the mean over all task-B examples of squared per-example gradients of the Gaussian NLL at s2_ref,
        in the units of H_B; sampled=True draws y ~ N(f, s2_ref) (a sampled-label Fisher, i.e. a GGN estimate), else the
        observed labels (the eFIM)."""
        model.eval()
        acc = [torch.zeros_like(p, dtype=torch.float64) for _, p in named]
        for i in range(N_B):
            model.zero_grad(set_to_none=True)
            f = model(xb4[i : i + 1], "b")
            y = f.detach().squeeze(1) + math.sqrt(s2_ref) * torch.randn(1, generator=pgen).to(dev) if sampled else yb_tr[i : i + 1]
            gnll(f, y, s2_ref).sum().backward()
            for a_, (_, p) in zip(acc, named):
                if p.grad is not None:
                    a_.add_(p.grad.double().pow(2))
        model.zero_grad(set_to_none=True)
        model.train()
        return N_A * torch.cat([a_.flatten() for a_ in acc]) / N_B

    def noise_variants(H_a, H_b, fb, s2_ref: float, kobj=None) -> dict:
        """R16, at the final weights and precisions: the evidence's sigma^2 under alternative task-B curvatures, its
        Proposition check, and (delta, sigma^2) re-optimized with and without the batch-size factor m."""
        model.eval()
        with torch.no_grad():
            fv = torch.cat([model(xvb[i : i + 500], "b") for i in range(0, 5000, 500)])
        model.train()
        vres, tres = float((fv.squeeze(1) - yb_val).pow(2).mean()), float((fb.squeeze(1) - yb_tr).pow(2).mean())
        out = {"val_resid_var": vres, "train_resid_var": tres, "n_a": N_A, "n_b": N_B}

        def score(name: str, obj, expo: int, nscale: float) -> None:
            s2, edge = sigma2_argmax(obj, log_delta)
            row = {"sigma2": s2, "edge": edge, "ratio_val": s2 / vres, "val_nll": float(gnll(fv, yb_val, s2).mean()), "expo": expo, "nscale": nscale}
            if hasattr(obj, "gamma_b"):
                g = obj.gamma_b(log_delta, torch.tensor(math.log(s2), dtype=torch.float64, device=dev))
                row.update({"gamma_b": g, "prop_ratio": s2 * (1 - expo * g / (nscale * N_A)) / tres})
            out[name] = row

        if kobj is not None:  # K-FAC probes: the eFIM scaling the runs used against the MC Fisher's own sigma^-2 scaling
            for e in (2, 1):
                kobj.expo = e
                score(f"kfac_expo{e}", kobj, e, 1.0)
            kobj.expo = 2
            return out
        score("efim_acc", SigmaObj(H_a, H_b, fb, yb_tr, s2_ref), 2, 1.0)
        score("gn_scale_acc", SigmaObj(H_a, H_b, fb, yb_tr, s2_ref, expo=1), 1, 1.0)
        score("honest_count", SigmaObj(H_a, H_b, fb, yb_tr, s2_ref, nscale=N_B / N_A), 2, N_B / N_A)
        score("efim_probe", SigmaObj(H_a, probe_b(False, s2_ref), fb, yb_tr, s2_ref), 2, 1.0)
        score("ggn_probe", SigmaObj(H_a, probe_b(True, s2_ref), fb, yb_tr, s2_ref, expo=1), 1, 1.0)
        for name, sa, sb in (("with_m_reopt", 1.0, 1.0), ("no_m", 1.0 / args.m_a, 1.0 / args.m_b)):  # static scale check
            obj = SigmaObj(H_a * sa, H_b * sb, fb, yb_tr, s2_ref)
            ld, ls2 = log_delta.clone().double().requires_grad_(True), log_s2.clone().double().requires_grad_(True)
            opt_h = torch.optim.Adam([ld, ls2], lr=0.05)
            for _ in range(1000):
                opt_h.zero_grad()
                (-obj.logml(ld, ls2)).backward()
                opt_h.step()
            s2 = float(ls2.detach().exp())
            out[name] = {"log10_delta": (ld.detach() / math.log(10)).tolist(), "sigma2": s2, "ratio_val": s2 / vres, "val_nll": float(gnll(fv, yb_val, s2).mean())}
        return out

    def hyper_update_temp(obj: TempObj, log_delta, log_w, learn_delta: bool, steps: int, lr: float):
        ld = log_delta.clone().double().requires_grad_(learn_delta)
        lw = log_w.clone().double().requires_grad_(True)
        opt_h = torch.optim.Adam([ld, lw] if learn_delta else [lw], lr=lr)
        for _ in range(steps):
            opt_h.zero_grad()
            (-obj.logml(ld, lw)).backward()
            opt_h.step()
        return ld.detach(), lw.detach()

    history = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        ia = torch.randint(0, N_A, (args.m_a,), generator=gen).to(dev)
        ib = torch.randint(0, N_B, (args.m_b,), generator=gen).to(dev)
        wa, wb = float(log_w[0].exp()), float(log_w[1].exp())
        # task A gradient
        model.zero_grad(set_to_none=True)
        F.cross_entropy(wa * model(xa[ia], "a"), ya[ia]).backward()
        ga = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for _, p in named]
        # task B gradient
        model.zero_grad(set_to_none=True)
        if reg:
            if args.sigma_mode == "ml":
                log_s2_param.grad = None
                gnll(model(xb4[ib], "b"), yb_tr[ib], log_s2_param.exp()).mean().backward()
            else:  # fixed, evidence: the current sigma^2; separate: the fixed training variance (R12)
                gnll(model(xb4[ib], "b"), yb_tr[ib], args.sigma2_init if args.sigma_mode == "separate" else float(log_s2.exp())).mean().backward()
        else:
            F.cross_entropy(wb * model(xb4[ib], "b"), kb4[ib]).backward()
        gb = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for _, p in named]
        with torch.no_grad():
            d = log_delta.exp().float()
            for i, (n_, p) in enumerate(named):
                v_a[i].mul_(args.beta2).addcmul_(ga[i], ga[i], value=1 - args.beta2)
                v_b[i].mul_(args.beta2).addcmul_(gb[i], gb[i], value=1 - args.beta2)
                if n_ in fac:  # R13: per-task Shampoo-style factors of the minibatch gradient matrices
                    Ga, Gb = mat(ga[i]), mat(gb[i])
                    fac[n_]["La"].mul_(args.beta2).add_(Ga @ Ga.T, alpha=1 - args.beta2)
                    fac[n_]["Ra"].mul_(args.beta2).add_(Ga.T @ Ga, alpha=1 - args.beta2)
                    fac[n_]["Lb"].mul_(args.beta2).add_(Gb @ Gb.T, alpha=1 - args.beta2)
                    fac[n_]["Rb"].mul_(args.beta2).add_(Gb.T @ Gb, alpha=1 - args.beta2)
                p.grad = ga[i] + gb[i]
                if active:
                    p.grad.add_(p, alpha=float(d[param_group[i]]) / N_A)
        if args.optimizer == "shampoo":
            opt.step(args.lr)
        else:
            opt.step()
        if opt_s is not None:
            opt_s.step()
            log_s2 = log_s2_param.detach().double()
        if step % args.update_every == 0:
            rec = {"step": step, **evaluate(model), "seconds": time.time() - t0}
            if (args.sigma_mode in ("evidence", "separate") or args.arm == "kron_own") and step >= args.burnin:  # σ²-aware objectives (R9–R13)
                bc2 = 1 - args.beta2**step
                H_a = N_A * torch.cat([(args.m_a * v_a[i]).flatten() / bc2 for i in range(len(named))])
                H_b = N_A * torch.cat([(args.m_b * v_b[i]).flatten() / bc2 for i in range(len(named))])
                fb = None
                if reg:
                    model.eval()
                    with torch.no_grad():
                        fb = torch.cat([model(xb4[i : i + 500], "b") for i in range(0, N_B, 500)])
                    model.train()
                s2_ref = args.sigma2_init if args.sigma_mode in ("separate", "fixed") else float(log_s2.exp())  # the variance the gradients were computed with
                if args.arm == "kron_own":
                    obj = KronOwnObj(bc2, fb, yb_tr if reg else None, s2_ref)
                elif args.arm.startswith("kfac"):
                    sampled = args.arm == "kfac_mc"
                    obj = KFACSigmaObj(task_kfac("a", xa, ya, args.probe_n_a, sampled), task_kfac("b", xb4, yb_tr, N_B, sampled), fb, yb_tr if reg else None, s2_ref)
                else:
                    obj = SigmaObj(H_a, H_b, fb, yb_tr, s2_ref)
                ld = log_delta.clone().double().requires_grad_(args.arm in ("pertask", "kron_own", "kfac", "kfac_mc"))
                learn_s2 = args.sigma_mode in ("evidence", "separate")
                ls2 = log_s2.clone().double().requires_grad_(learn_s2)
                hp = [x for x, f in ((ld, args.arm in ("pertask", "kron_own", "kfac", "kfac_mc")), (ls2, learn_s2)) if f]
                opt_h = torch.optim.Adam(hp, lr=args.hyper_lr)
                for _ in range(args.hyper_steps):
                    opt_h.zero_grad()
                    (-obj.logml(ld, ls2)).backward()
                    opt_h.step()
                log_delta, log_s2 = ld.detach(), ls2.detach()
                if args.noise_variants and step == args.steps and reg and args.arm in ("pertask", "kfac", "kfac_mc"):
                    rec["noise_variants"] = noise_variants(H_a, H_b, fb, s2_ref, obj if args.arm.startswith("kfac") else None)
                rec.update({"log10_delta": (log_delta / math.log(10)).tolist(), "log10_sigma2": float(log_s2 / math.log(10)), "gamma_over_P": obj.gamma_over_P(log_delta, log_s2)})
                print(f"{args.arm}+sigma step={step} A val={rec['val_loss_a']:.3f}/{rec['val_acc_a']:.3f} B nll={rec['val_loss_b']:.3f} resid={rec['val_resid_var_b']:.3f} log10 delta=" + " ".join(f"{g}:{x:+.2f}" for g, x in zip(groups, rec["log10_delta"])) + f" log10 sigma2={rec['log10_sigma2']:+.2f}", flush=True)
            elif args.temp and step >= args.burnin:
                bc2 = 1 - args.beta2**step
                H_a = N_A * torch.cat([(args.m_a * v_a[i]).flatten() / bc2 for i in range(len(named))])
                H_b = N_A * torch.cat([(args.m_b * v_b[i]).flatten() / bc2 for i in range(len(named))])
                ip = torch.randint(0, N_A, (args.probe_n_a,), generator=pgen).to(dev)
                model.eval()
                with torch.no_grad():
                    za = torch.cat([model(xa[ip[i : i + 500]], "a") for i in range(0, ip.numel(), 500)])
                    zb = torch.cat([model(xb4[i : i + 500], "b") for i in range(0, N_B, 500)])
                model.train()
                obj = TempObj(H_a, H_b, za, ya[ip], zb, kb4, log_w.exp())
                log_delta, log_w = hyper_update_temp(obj, log_delta, log_w, args.arm == "pertask", args.hyper_steps, args.hyper_lr)
                rec.update({"log10_delta": (log_delta / math.log(10)).tolist(), "log10_w": (log_w / math.log(10)).tolist(), "gamma_over_P": obj.gamma_over_P(log_delta, log_w)})
                print(f"{args.arm}+temp step={step} A val={rec['val_loss_a']:.3f}/{rec['val_acc_a']:.3f} B val={rec['val_loss_b']:.3f}/{rec['val_acc_b']:.3f} log10 delta=" + " ".join(f"{g}:{x:+.2f}" for g, x in zip(groups, rec["log10_delta"])) + f" log10 w={rec['log10_w'][0]:+.2f}/{rec['log10_w'][1]:+.2f}", flush=True)
            elif args.arm in ("pertask", "shared", "kfac", "kfac_mc") and step >= args.burnin:
                bc2 = 1 - args.beta2**step
                if args.arm.startswith("kfac"):
                    sampled = args.arm == "kfac_mc"
                    fa = task_kfac("a", xa, ya, args.probe_n_a, sampled)
                    fb = task_kfac("b", xb4, kb4, N_B, sampled)
                    comb = {}
                    for layer in layer_params:
                        parts = [f[layer] for f in (fa, fb) if layer in f]
                        if parts:
                            comb[layer] = (sum(a for a, _ in parts) / len(parts), sum(b for _, b in parts))
                    obj = KronObj(comb)
                elif args.arm == "pertask":
                    H = N_A * torch.cat([(args.m_a * v_a[i] + args.m_b * v_b[i]).flatten() / bc2 for i in range(len(named))])
                elif args.arm == "shared":
                    H = N_A * args.m_a * torch.cat([(opt.state[p]["exp_avg_sq"] / bc2).flatten() for _, p in named])
                if not args.arm.startswith("kfac"):
                    obj = Obj(H)
                log_delta = hyper_update(obj, log_delta, args.hyper_steps, args.hyper_lr)
                rec.update({"log10_delta": (log_delta / math.log(10)).tolist(), "gamma_over_P": obj.gamma_over_P(log_delta)})
                print(f"{args.arm} step={step} A val={rec['val_loss_a']:.3f}/{rec['val_acc_a']:.3f} B val={rec['val_loss_b']:.3f}/{rec['val_acc_b']:.3f} train_a={rec['train_loss_a']:.3f} train_b={rec['train_loss_b']:.3f} log10 delta=" + " ".join(f"{g}:{x:+.2f}" for g, x in zip(groups, rec["log10_delta"])), flush=True)
            else:
                print(f"{args.arm} step={step} A val={rec['val_loss_a']:.3f}/{rec['val_acc_a']:.3f} B val={rec['val_loss_b']:.3f}/{rec['val_acc_b']:.3f} train_b={rec['train_loss_b']:.3f}", flush=True)
            history.append(rec)
    final = evaluate(model)
    out = {"arm": args.arm, "groups_mode": args.groups, "fixed_log10_delta": args.fixed_log10_delta, "fixed_log10_delta_b": args.fixed_log10_delta_b, "n_a": N_A, "n_b": N_B, "m_a": args.m_a, "m_b": args.m_b, "steps": args.steps, "seed": args.seed, "groups": groups,
           **{"final_" + k: v for k, v in final.items()}, "final_log10_delta": (log_delta / math.log(10)).tolist() if active else None, "temp": args.temp,
           "final_log10_w": (log_w / math.log(10)).tolist() if args.temp else None, "task_b": args.task_b, "sigma_mode": args.sigma_mode, "noise_sigma": args.noise_sigma, "head_b": args.head_b, "optimizer": args.optimizer,
           "final_sigma2": float(log_s2.exp()) if reg else None, "noise_variants": next((r["noise_variants"] for r in history if "noise_variants" in r), None), "history": history, "seconds": time.time() - t0}
    with open(args.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(f"RESULT {args.arm} d={args.fixed_log10_delta} db={args.fixed_log10_delta_b} A {final['val_loss_a']:.3f}/{final['val_acc_a']:.3f} B {final['val_loss_b']:.3f}/{final['val_acc_b']:.3f} sum={final['val_loss_a'] + final['val_loss_b']:.3f}" + ((" log10 delta " + " ".join(f"{g}:{x:+.2f}" for g, x in zip(groups, out["final_log10_delta"]))) if active else ""), flush=True)


if __name__ == "__main__":
    main()
