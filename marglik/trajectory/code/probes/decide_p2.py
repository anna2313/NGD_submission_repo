"""Apply the pre-registered P2 criteria to gpu/results/lm_optimizers_compare.jsonl."""

import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

S = Path(__file__).resolve().parent / "gpu" / "results"
rows = [json.loads(l) for l in (S / "lm_optimizers_compare.jsonl").read_text().splitlines() if l.strip()] if (S / "lm_optimizers_compare.jsonl").exists() else []
METHODS = ["adamw", "shampoo", "muon", "ef_shampoo"]


def main() -> None:
    by = defaultdict(list)
    for r in rows:
        if not r["diverged"] and r["val_loss"] == r["val_loss"]:
            by[(r["method"], r["m"], r["lr"])].append(r["val_loss"])
    lrs = sorted({k[2] for k in by})
    ms = sorted({k[1] for k in by})
    lines = ["# P2 optimizer comparison (final val loss, byte-level nats; mean over seeds)", "", "| m | method | " + " | ".join(f"lr {lr:g}" for lr in lrs) + " | best | n seeds at best |", "| --- " * (4 + len(lrs)) + "|"]
    best = {}
    for m in ms:
        for meth in METHODS:
            cells = []
            cand = []
            for lr in lrs:
                v = by.get((meth, m, lr))
                if v:
                    cells.append(f"{st.mean(v):.4f}" + (f" ±{st.stdev(v) / math.sqrt(len(v)):.4f}" if len(v) > 1 else ""))
                    cand.append((st.mean(v), lr, len(v)))
                else:
                    cells.append("div/–")
            if cand:
                b = min(cand)
                best[(meth, m)] = b
                lines.append(f"| {m} | {meth} | " + " | ".join(cells) + f" | {b[0]:.4f} @ {b[1]:g} | {b[2]} |")
    lines.append("")

    def diff(a, b, m):
        if (a, m) in best and (b, m) in best:
            return best[(a, m)][0] - best[(b, m)][0]
        return None

    d = diff("shampoo", "muon", 512)
    if d is not None:
        lines.append(f"P2a m=512 shampoo - muon = {d:+.4f} -> " + ("Shampoo ~ Muon (accumulation adds nothing)" if abs(d) <= 0.01 else ("shampoo better: EMA of GG^T matters" if d < 0 else "muon better")))
    d = diff("ef_shampoo", "shampoo", 32)
    if d is not None:
        lines.append(f"P2b m=32 ef_shampoo - shampoo = {d:+.4f} -> " + ("eFIM-factor correction does not matter" if abs(d) <= 0.01 else ("correction helps at small batch" if d < 0 else "correction hurts")))
    d = diff("shampoo", "muon", 32)
    if d is not None:
        lines.append(f"P2c m=32 shampoo - muon = {d:+.4f} -> " + ("Fisher-like accumulation helps when noise-dominated" if d < -0.01 else ("Muon sufficient at both batch sizes" if abs(d) <= 0.01 else "muon better")))
    for m in ms:
        d = diff("shampoo", "adamw", m)
        if d is not None:
            lines.append(f"reference m={m}: shampoo - adamw = {d:+.4f}; " + ", ".join(f"{meth} - adamw = {diff(meth, 'adamw', m):+.4f}" for meth in ("muon", "ef_shampoo") if diff(meth, "adamw", m) is not None))
    (Path(__file__).resolve().parent / "p2_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
