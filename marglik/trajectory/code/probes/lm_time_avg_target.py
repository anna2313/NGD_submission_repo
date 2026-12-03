"""S1c: is Adam's v-hat the EMA of the per-step predicted target along the trajectory?

v_t = (1 - b2) sum_k b2^k g_{B, t-k}^2, and the identity gives E[g_{B,s}^2] = F_s/m + (1 - 1/m) gbar_s^2 at each iterate s.
The single-iterate probe compares v_t with the target at s = t only. Here we also form the EMA-weighted average of the
target over the last `window` steps (probing every `every` steps) and compare v_t with that.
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
from language_model_experiments.data import load_lm_datasets  # noqa: E402
from language_model_experiments.models import build_model  # noqa: E402
from lm_probe_size import cos, group_of, sample_windows  # noqa: E402


def grad_sums(model, params, names, tokens, R: int, n: int, gen, chunk: int, dev) -> tuple[torch.Tensor, torch.Tensor]:
    def seq_loss(p, xs, ys):
        logits = functional_call(model, p, (xs.unsqueeze(0),))[0]
        return F.cross_entropy(logits, ys)

    per_seq = vmap(grad(seq_loss), in_dims=(None, 0, 0), chunk_size=chunk)
    numel = sum(p.numel() for p in params.values())
    sum_g = torch.zeros(numel, device=dev, dtype=torch.float64)
    sum_g2 = torch.zeros(numel, device=dev, dtype=torch.float64)
    x, y = sample_windows(tokens, n, R, gen)
    x, y = x.to(dev), y.to(dev)
    for i in range(0, n, chunk):
        g = per_seq(params, x[i : i + chunk], y[i : i + chunk])
        flat = torch.cat([g[k].reshape(g[k].size(0), -1) for k in names], dim=1).double()
        sum_g += flat.sum(0)
        sum_g2 += flat.pow(2).sum(0)
    return sum_g, sum_g2


def parts(sum_g: torch.Tensor, sum_g2: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Unbiased per-coordinate F and gbar^2 estimates."""
    fisher = sum_g2 / n
    gsq = (n * (sum_g / n).pow(2) - fisher) / (n - 1)
    return fisher, gsq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wikitext103")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--batches", type=int, nargs="+", default=[512])
    ap.add_argument("--beta2s", type=float, nargs="+", default=[0.999, 0.95])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--window", type=int, nargs="+", default=[2000, 60], help="per beta2: steps before the end over which targets are averaged")
    ap.add_argument("--every", type=int, nargs="+", default=[25, 1], help="per beta2: probe spacing in steps inside the window")
    ap.add_argument("--probe_n", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spike_factor", type=float, default=0.0, help="if > 0: save g_B^2 of steps whose |g|^2 >= factor x running median (last 100 steps) and reconstruct v from window targets + spikes")
    ap.add_argument("--out", default="probes/results/lm_time_avg_target.jsonl")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    R = args.context
    train, val, _, tok = load_lm_datasets(args.dataset, "./data", R)
    tokens = train.tokens
    for m in args.batches:
        for b2, window, every in zip(args.beta2s, args.window, args.every):
            torch.manual_seed(args.seed)
            gen = torch.Generator().manual_seed(args.seed)
            model = build_model("tiny_transformer", tok.vocab_size, R, 4, 4, 256, 0.0).to(dev)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, b2), eps=1e-8, weight_decay=args.weight_decay)
            names = [n for n, _ in model.named_parameters()]
            slices, off = {}, 0
            for n, p in model.named_parameters():
                slices.setdefault(group_of(n), []).append(slice(off, off + p.numel()))
                off += p.numel()
            idx_of = {g: torch.cat([torch.arange(s.start, s.stop) for s in sl]).to(dev) for g, sl in slices.items()}
            numel = off
            ema_f = torch.zeros(numel, device=dev, dtype=torch.float64)
            ema_gsq = torch.zeros(numel, device=dev, dtype=torch.float64)
            wsum = 0.0
            probe_steps = list(range(args.steps - window, args.steps + 1, every))
            trace = []  # per-step (train loss, |g_B|^2) to detect loss spikes remembered by v
            saved: dict[int, torch.Tensor] = {}  # step -> g_B^2 vector for candidate spike steps
            t0 = time.time()
            for step in range(1, args.steps + 1):
                x, y = sample_windows(tokens, m, R, gen)
                opt.zero_grad(set_to_none=True)
                logits = model(x.to(dev))
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.to(dev).reshape(-1))
                loss.backward()
                gsq = float(sum(p.grad.double().pow(2).sum() for p in model.parameters() if p.grad is not None))
                trace.append((round(loss.item(), 4), gsq))
                if args.spike_factor > 0 and len(saved) < 50:
                    prev = [g for _, g in trace[-101:-1]]
                    if step <= 5 or (len(prev) >= 5 and gsq >= args.spike_factor * sorted(prev)[len(prev) // 2]):
                        saved[step] = torch.cat([p.grad.double().pow(2).flatten() for p in model.parameters()]).cpu()
                opt.step()
                if step % 500 == 0:
                    print(f"m={m} beta2={b2} step={step} loss={loss.item():.3f} t={time.time() - t0:.0f}s", flush=True)
                if step in probe_steps:
                    params = {k: v.detach() for k, v in model.named_parameters()}
                    sg, sg2 = grad_sums(model, params, names, tokens, R, args.probe_n, gen, args.chunk, dev)
                    f_s, gsq_s = parts(sg, sg2, args.probe_n)
                    w = b2 ** (args.steps - step)  # EMA weight of the batch at this step, seen from the final v
                    ema_f += w * f_s
                    ema_gsq += w * gsq_s
                    wsum += w
            v = torch.cat([(opt.state[p]["exp_avg_sq"] / (1 - b2**args.steps)).flatten() for p in model.parameters()]).double()
            with torch.no_grad():
                xv, yv = sample_windows(val.tokens, 512, R, gen)
                lv = model(xv.to(dev))
                val_loss = float(F.cross_entropy(lv.reshape(-1, lv.size(-1)), yv.to(dev).reshape(-1)))
            # second, independent final probe so "final target" is not the same sample as the last EMA snapshot
            params = {k: v_.detach() for k, v_ in model.named_parameters()}
            sg, sg2 = grad_sums(model, params, names, tokens, R, args.probe_n, gen, args.chunk, dev)
            f_fin, gsq_fin = parts(sg, sg2, args.probe_n)
            alpha = 1.0 / m
            t_fin = alpha * f_fin + (1 - alpha) * gsq_fin
            t_avg = alpha * ema_f / wsum + (1 - alpha) * ema_gsq / wsum
            recon = None
            if args.spike_factor > 0:
                g2 = [g for _, g in trace]
                ref = sorted(g2[5:105])[50] if len(g2) > 105 else sorted(g2)[len(g2) // 2]
                spike_steps = sorted(t for t in saved if t > 5 or g2[t - 1] >= args.spike_factor * ref)
                spike_steps = [t for t in spike_steps if t not in probe_steps]
                spike_acc = torch.zeros_like(ema_f)
                for t in spike_steps:
                    spike_acc += (b2 ** (args.steps - t)) * saved[t].to(dev)
                win = every * (alpha * ema_f + (1 - alpha) * ema_gsq)  # sampled window targets, scaled to every step
                norm_c = (1 - b2) / (1 - b2 ** args.steps)
                v_win = norm_c * win
                v_full = norm_c * (win + spike_acc)
                recon = {"spike_steps": spike_steps, "spike_g2": [g2[t - 1] for t in spike_steps], "spike_loss": [trace[t - 1][0] for t in spike_steps],
                         "cos_v_recon_window": cos(v, v_win), "cos_v_recon_full": cos(v, v_full),
                         "log10_v_over_recon_window": math.log10(float(v.norm() / v_win.norm())), "log10_v_over_recon_full": math.log10(float(v.norm() / v_full.norm())),
                         "spike_norm_share": float((norm_c * spike_acc).norm() / v_full.norm()),
                         "spike_trace_share": float(sum((b2 ** (args.steps - t)) * g2[t - 1] for t in spike_steps) / sum((b2 ** (args.steps - t)) * g2[t - 1] for t in range(1, args.steps + 1)))}

            def summary(sl=None) -> dict:
                s = slice(None) if sl is None else sl
                return {
                    "cos_v_t_final": cos(v[s], t_fin[s]), "cos_v_t_avg": cos(v[s], t_avg[s]), "cos_t_final_t_avg": cos(t_fin[s], t_avg[s]),
                    "cos_v_gsq_final": cos(v[s], gsq_fin[s]), "cos_v_gsq_avg": cos(v[s], ema_gsq[s]), "cos_gsq_final_gsq_avg": cos(gsq_fin[s], ema_gsq[s]),
                    "cos_v_F_final": cos(v[s], f_fin[s]), "cos_v_F_avg": cos(v[s], ema_f[s]), "cos_F_final_F_avg": cos(f_fin[s], ema_f[s]),
                    "log10_v_over_t_final": math.log10(float(v[s].norm() / t_fin[s].norm())),
                    "log10_v_over_t_avg": math.log10(float(v[s].norm() / t_avg[s].norm())),
                    "b_noise_final": float((f_fin[s] - gsq_fin[s]).sum() / gsq_fin[s].sum().clamp_min(1e-30)),
                    "b_noise_avg": float((ema_f[s] - ema_gsq[s]).sum() / ema_gsq[s].sum().clamp_min(1e-30)),
                }

            rec = {"m": m, "beta2": b2, "steps": args.steps, "window": window, "every": every, "probe_n": args.probe_n, "n_probes": len(probe_steps),
                   "val_loss": val_loss, "seed": args.seed, "seconds": time.time() - t0, "all": summary(),
                   "groups": {g: summary(ix) for g, ix in idx_of.items()}, "lr": args.lr, "trace": trace, "recon": recon}
            with open(args.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            a = rec["all"]
            print(f"RESULT m={m} beta2={b2} val={val_loss:.3f} cos(v,t_final)={a['cos_v_t_final']:.2f} cos(v,t_avg)={a['cos_v_t_avg']:.2f} "
                  f"cos(t_final,t_avg)={a['cos_t_final_t_avg']:.2f} cos(v,gsq_avg)={a['cos_v_gsq_avg']:.2f} cos(v,F_avg)={a['cos_v_F_avg']:.2f} "
                  f"log10(v/t_avg)={a['log10_v_over_t_avg']:+.2f} B_final={a['b_noise_final']:.0f} B_avg={a['b_noise_avg']:.0f}", flush=True)
            if recon is not None:
                print(f"RECON m={m} beta2={b2} spikes={recon['spike_steps']} cos(v,recon_window)={recon['cos_v_recon_window']:.2f} cos(v,recon_full)={recon['cos_v_recon_full']:.2f} "
                      f"log10(v/recon_full)={recon['log10_v_over_recon_full']:+.2f} spike_norm_share={recon['spike_norm_share']:.2f} spike_trace_share={recon['spike_trace_share']:.2f}", flush=True)
            del model, opt
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
