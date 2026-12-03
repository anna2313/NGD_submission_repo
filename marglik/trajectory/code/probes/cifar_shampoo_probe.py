"""C2: the Kronecker identity and the Shampoo update direction on a convnet (CIFAR-10, BatchNorm-free so that per-example
gradients are well defined). Conv kernels [o, i, kh, kw] are treated as [o, i*kh*kw] matrices, as Shampoo does.
Same metrics as the LM probe (lm_shampoo_probe.py): identity cos/ratio from 256 direct minibatches (split halves),
signal share, per-direction dominance, cos of the Shampoo update to the eFIM whitening and to the Muon polar factor."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parent if (HERE.parent / "language_model_experiments").exists() else Path.cwd()
sys.path.insert(0, str(REPO))
from lm_lr_decay import lr_at  # noqa: E402
from lm_shampoo_probe import Shampoo, erank, fcos, inv_root, polar  # noqa: E402


class ConvNet(nn.Module):
    """VGG-style 6-conv network without normalisation (~1.2M parameters)."""

    def __init__(self, width: int = 64, n_classes: int = 10):
        super().__init__()
        w = width
        self.c1 = nn.Conv2d(3, w, 3, padding=1)
        self.c2 = nn.Conv2d(w, w, 3, padding=1)
        self.c3 = nn.Conv2d(w, 2 * w, 3, padding=1)
        self.c4 = nn.Conv2d(2 * w, 2 * w, 3, padding=1)
        self.c5 = nn.Conv2d(2 * w, 4 * w, 3, padding=1)
        self.c6 = nn.Conv2d(4 * w, 4 * w, 3, padding=1)
        self.fc = nn.Linear(4 * w, n_classes)

    def forward(self, x):
        x = F.relu(self.c2(F.relu(self.c1(x))))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.c4(F.relu(self.c3(x))))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.c6(F.relu(self.c5(x))))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


def mat(g: torch.Tensor) -> torch.Tensor:
    """Shampoo's matrix view of a weight gradient: [o, i*kh*kw] for convs, [o, i] for linear."""
    return g.reshape(g.shape[0], -1)


class ConvShampoo(Shampoo):
    """Shampoo over the matrix view of every weight with >= 2 dims; biases use AdamW."""

    def __init__(self, named_params, lr, b1, b2, eps, wd, precond_every, eps_rel, dev):
        self.lr, self.b1, self.b2, self.eps, self.wd, self.every, self.eps_rel = lr, b1, b2, eps, wd, precond_every, eps_rel
        self.params = list(named_params)
        self.state = {}
        for n, p in self.params:
            st = {"m": torch.zeros_like(p), "v": torch.zeros_like(p)}
            if p.dim() >= 2:
                o, i = mat(p).shape
                st["L"] = torch.zeros(o, o, device=dev)
                st["R"] = torch.zeros(i, i, device=dev)
                st["Lp"] = torch.eye(o, device=dev, dtype=torch.float64)
                st["Rp"] = torch.eye(i, device=dev, dtype=torch.float64)
            self.state[n] = st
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
            if p.dim() >= 2:
                G = mat(g)
                st["L"].mul_(self.b2).add_(G @ G.T, alpha=1 - self.b2)
                st["R"].mul_(self.b2).add_(G.T @ G, alpha=1 - self.b2)
                if self.t % self.every == 0 or self.t == 1:
                    st["Lp"] = inv_root(st["L"] / bc2, 0.25, self.eps_rel)
                    st["Rp"] = inv_root(st["R"] / bc2, 0.25, self.eps_rel)
                upd = (st["Lp"] @ mat(st["m"] / bc1).double() @ st["Rp"]).float().reshape(p.shape)
                upd.mul_(adam.norm() / upd.norm().clamp_min(1e-30))
            else:
                upd = adam
            p.mul_(1 - lr * self.wd).add_(upd, alpha=-lr)


def load_cifar(dev):
    import torchvision

    tr = torchvision.datasets.CIFAR10("./data", train=True, download=False)
    te = torchvision.datasets.CIFAR10("./data", train=False, download=False)
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)

    def prep(ds):
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float() / 255.0
        return ((x - mean) / std).to(dev), torch.tensor(ds.targets).to(dev)

    return prep(tr), prep(te)


def per_example_factor_sums(model, params, names, shapes, X, Y, n, gen, chunk, dev):
    def ex_loss(p, x1, y1):
        return F.cross_entropy(functional_call(model, p, (x1.unsqueeze(0),)), y1.unsqueeze(0))

    per_ex = vmap(grad(ex_loss), in_dims=(None, 0, 0), chunk_size=chunk)
    acc = {k: {"L": torch.zeros(shapes[k][0], shapes[k][0], device=dev, dtype=torch.float64),
               "R": torch.zeros(shapes[k][1], shapes[k][1], device=dev, dtype=torch.float64),
               "G": torch.zeros(*shapes[k], device=dev, dtype=torch.float64)} for k in names}
    idx = torch.randint(0, X.size(0), (n,), generator=gen).to(dev)
    for i in range(0, n, chunk):
        g = per_ex(params, X[idx[i : i + chunk]], Y[idx[i : i + chunk]])
        for k in names:
            Gk = g[k].reshape(g[k].size(0), shapes[k][0], -1).double()
            acc[k]["L"] += torch.einsum("boi,bpi->op", Gk, Gk)
            acc[k]["R"] += torch.einsum("boi,boj->ij", Gk, Gk)
            acc[k]["G"] += Gk.sum(0)
    return acc


def minibatch_factor_means(model, names, X, Y, m, K, gen, dev):
    acc = {k: {"L": None, "R": None} for k in names}
    pdict = dict(model.named_parameters())
    for _ in range(K):
        idx = torch.randint(0, X.size(0), (m,), generator=gen).to(dev)
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(X[idx]), Y[idx]).backward()
        for k in names:
            G = mat(pdict[k].grad).double()
            L, Rr = G @ G.T, G.T @ G
            acc[k]["L"] = L if acc[k]["L"] is None else acc[k]["L"] + L
            acc[k]["R"] = Rr if acc[k]["R"] is None else acc[k]["R"] + Rr
    model.zero_grad(set_to_none=True)
    return {k: {"L": v["L"] / K, "R": v["R"] / K} for k, v in acc.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="+", default=[32, 512])
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--ckpts", type=int, nargs="+", default=[1000, 2000, 4000])
    ap.add_argument("--probe_n", type=int, default=2048)
    ap.add_argument("--direct_K", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--precond_every", type=int, default=5)
    ap.add_argument("--eps_rel", type=float, default=1e-6)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="probes/results/cifar_shampoo_probe.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    (X, Y), (Xt, Yt) = load_cifar(dev)
    for m in args.batches:
        torch.manual_seed(args.seed)
        gen = torch.Generator().manual_seed(args.seed)
        model = ConvNet(args.width).to(dev)
        model.train()
        opt = ConvShampoo(model.named_parameters(), args.lr, 0.9, args.beta2, 1e-8, args.weight_decay, args.precond_every, args.eps_rel, dev)
        names = [n for n, p in model.named_parameters() if p.dim() >= 2]
        shapes = {n: tuple(mat(p).shape) for n, p in model.named_parameters() if p.dim() >= 2}
        t0 = time.time()
        for step in range(1, args.steps + 1):
            lr = lr_at(step, args.steps, "constant", 0, args.lr)
            idx = torch.randint(0, X.size(0), (m,), generator=gen).to(dev)
            xb = X[idx]
            if torch.rand(1, generator=gen).item() < 0.5:  # horizontal flip augmentation (batch-level, cheap)
                xb = xb.flip(3)
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), Y[idx])
            loss.backward()
            opt.step(lr)
            if step % 500 == 0:
                print(f"m={m} step={step} loss={loss.item():.3f} t={time.time() - t0:.0f}s", flush=True)
            if step in args.ckpts:
                params = {k: v.detach() for k, v in model.named_parameters()}
                with torch.no_grad():
                    model.eval()
                    acc_t = sum(float((model(Xt[i : i + 1000]).argmax(1) == Yt[i : i + 1000]).sum()) for i in range(0, Xt.size(0), 1000)) / Xt.size(0)
                    model.train()
                acc = per_example_factor_sums(model, params, names, shapes, X, Y, args.probe_n, gen, args.chunk, dev)
                A = minibatch_factor_means(model, names, X, Y, m, args.direct_K // 2, gen, dev)
                Bh = minibatch_factor_means(model, names, X, Y, m, args.direct_K // 2, gen, dev)
                direct = {k: {"L": 0.5 * (A[k]["L"] + Bh[k]["L"]), "R": 0.5 * (A[k]["R"] + Bh[k]["R"])} for k in names}
                n = args.probe_n
                layers = {}
                agg = {}
                for k in names:
                    F_L, F_R, Gbar = acc[k]["L"] / n, acc[k]["R"] / n, acc[k]["G"] / n
                    GG_L = (n * Gbar @ Gbar.T - F_L) / (n - 1)
                    GG_R = (n * Gbar.T @ Gbar - F_R) / (n - 1)
                    tgt_L = (F_L - GG_L) / m + GG_L
                    tgt_R = (F_R - GG_R) / m + GG_R
                    L_hat, R_hat = opt.factors(k)
                    L_hat, R_hat = L_hat.double(), R_hat.double()
                    sig_share = float(GG_L.trace() / tgt_L.trace().clamp_min(1e-30))
                    B_probe = float((F_L - GG_L).trace() / GG_L.trace().clamp_min(1e-30))
                    ratio_v = float(L_hat.trace() * m / F_L.trace().clamp_min(1e-30))
                    B_v = (m - 1) / (ratio_v - 1) if ratio_v > 1.02 else float("inf")
                    U_sh = opt.state[k]["Lp"] @ Gbar @ opt.state[k]["Rp"]
                    U_muon = polar(Gbar)
                    U_ef = inv_root(F_L, 0.25, args.eps_rel) @ Gbar @ inv_root(F_R, 0.25, args.eps_rel)
                    U_sig = inv_root(GG_L, 0.25, args.eps_rel) @ Gbar @ inv_root(GG_R, 0.25, args.eps_rel)
                    lam_s, Us = torch.linalg.eigh(0.5 * (GG_L + GG_L.T))
                    order = torch.argsort(lam_s, descending=True)
                    Us, lam_s = Us[:, order], lam_s[order].clamp_min(0)
                    noise_dir = torch.einsum("ij,jk,ki->i", Us.T, (F_L - GG_L) / m, Us).clamp_min(0)
                    sig_dom = lam_s > noise_dir
                    hl = fcos(A[k]["L"], Bh[k]["L"])
                    hr = fcos(A[k]["R"], Bh[k]["R"])
                    rec = {
                        "shape": shapes[k],
                        "n_signal_dominated_dirs": int(sig_dom.sum()), "signal_mass_in_dominated_dirs": float(lam_s[sig_dom].sum() / lam_s.sum().clamp_min(1e-30)),
                        "top_dir_signal_over_noise": float(lam_s[0] / noise_dir[0].clamp_min(1e-30)),
                        "identity_cos_L": fcos(direct[k]["L"], tgt_L), "identity_log10_ratio_L": math.log10(float(direct[k]["L"].norm() / tgt_L.norm())),
                        "identity_cos_R": fcos(direct[k]["R"], tgt_R), "identity_log10_ratio_R": math.log10(float(direct[k]["R"].norm() / tgt_R.norm())),
                        "direct_halves_cos_L": hl, "direct_halves_cos_R": hr,
                        "identity_cos_corrected_L": fcos(direct[k]["L"], tgt_L) / math.sqrt(max(0.5 * (1 + hl), 1e-12)),
                        "identity_cos_corrected_R": fcos(direct[k]["R"], tgt_R) / math.sqrt(max(0.5 * (1 + hr), 1e-12)),
                        "signal_share_L": sig_share, "B_probe_L": B_probe, "B_v_L": B_v, "log10_Lm_over_FL": math.log10(max(ratio_v, 1e-30)),
                        "cos_Lhat_target": fcos(L_hat, tgt_L), "cos_Lhat_FL": fcos(L_hat, F_L), "cos_Lhat_GG": fcos(L_hat, GG_L),
                        "erank_Lhat": erank(L_hat), "erank_FL": erank(F_L), "erank_GG": erank(GG_L), "erank_target": erank(tgt_L),
                        "cos_sh_muon": fcos(U_sh, U_muon), "cos_sh_ef": fcos(U_sh, U_ef), "cos_sh_sig": fcos(U_sh, U_sig), "cos_ef_muon": fcos(U_ef, U_muon),
                        "cos_sh_grad": fcos(U_sh, Gbar), "cos_muon_grad": fcos(U_muon, Gbar),
                    }
                    layers[k] = rec
                    agg.setdefault("identity_cos", []).append(min(rec["identity_cos_L"], rec["identity_cos_R"]))
                    agg.setdefault("identity_cos_corrected", []).append(min(rec["identity_cos_corrected_L"], rec["identity_cos_corrected_R"]))
                    agg.setdefault("direct_halves_cos", []).append(min(hl, hr))
                    agg.setdefault("identity_ratio", []).append(max(abs(rec["identity_log10_ratio_L"]), abs(rec["identity_log10_ratio_R"])))
                    agg.setdefault("signal_share", []).append(sig_share)
                    agg.setdefault("B_probe", []).append(B_probe)
                    agg.setdefault("B_v", []).append(min(B_v, 1e9))
                    for key in ("cos_sh_muon", "cos_sh_ef", "cos_sh_sig", "cos_ef_muon"):
                        agg.setdefault(key, []).append(rec[key])
                summary = {key: sum(v) / len(v) for key, v in agg.items()}
                summary["identity_cos_min"] = min(agg["identity_cos"])
                summary["identity_cos_corrected_min"] = min(agg["identity_cos_corrected"])
                summary["direct_halves_cos_min"] = min(agg["direct_halves_cos"])
                summary["identity_ratio_maxabs"] = max(agg["identity_ratio"])
                out = {"dataset": "cifar10", "model": f"convnet{args.width}", "m": m, "beta2": args.beta2, "lr": args.lr, "step": step, "test_acc": acc_t,
                       "seconds": time.time() - t0, "summary": summary, "layers": layers}
                with open(args.out, "a") as fh:
                    fh.write(json.dumps(out) + "\n")
                print(f"RESULT m={m} step={step} acc={acc_t:.3f} identity cos(min)={summary['identity_cos_min']:.3f} corrected(min)={summary['identity_cos_corrected_min']:.3f} "
                      f"halves(min)={summary['direct_halves_cos_min']:.3f} |ratio|max={summary['identity_ratio_maxabs']:.2f} signal_share={summary['signal_share']:.2f} "
                      f"cos(sh,muon)={summary['cos_sh_muon']:.2f} cos(sh,eF)={summary['cos_sh_ef']:.2f} cos(sh,sig)={summary['cos_sh_sig']:.2f} cos(eF,muon)={summary['cos_ef_muon']:.2f}", flush=True)
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
