"""Noise-scale estimation and matched-loss scoring, shared by probes and analysis (repair of review findings 2 and 4).

Definitions. For per-example gradients with second moment F (trace T = tr F) and mean gradient g (S = |g|^2), the
gradient-noise scale is B = (T - S) / S. Proposition 1 in trace gives, for a minibatch of m examples,
    r := m tr E[g_B g_B^T] / T = 1 + (m - 1) / (B + 1),   hence   B = (m - r) / (r - 1).
The estimator from an optimizer accumulator replaces tr E[g_B g_B^T] by tr v-hat (bias corrected). Earlier analyses
inverted a Euclidean-norm ratio |m v-hat| / |F| with (m - 1)/(ratio - 1); that is a different quantity and is kept only
as a labelled proxy (`implied_B_norm_proxy`).
"""

import math

import numpy as np


def implied_B_trace(m: int, tr_v: float, tr_F: float) -> float:
    """Exact trace inversion of the minibatch identity. Returns nan when r is outside (1, m) (not invertible)."""
    r = m * tr_v / tr_F
    if not (1.0 < r < m) or not math.isfinite(r):
        return float("nan")
    return (m - r) / (r - 1.0)


def implied_B_norm_proxy(m: int, log10_ratio: float) -> float:
    """The quantity used before the repair: (m - 1)/(ratio - 1) with ratio = |m v-hat|_2 / |F|_2. A proxy, not B."""
    ratio = 10**log10_ratio
    return (m - 1) / (ratio - 1) if ratio > 1.02 else float("nan")


def direct_B(tr_F: float, sum_gbar_sq_unbiased: float) -> float:
    """B from a probe: (tr F - |g|^2) / |g|^2 with an unbiased estimate of |g|^2."""
    if sum_gbar_sq_unbiased <= 0:
        return float("nan")
    return (tr_F - sum_gbar_sq_unbiased) / sum_gbar_sq_unbiased


def matched_spread(curves: dict, n_grid: int = 20) -> dict:
    """Spread (max/min ratio across curves) of a positive quantity at matched loss.

    `curves` maps a key (e.g. batch size) to a list of (loss, value) points. Non-finite points are dropped first. The
    common loss support is [max of per-curve minima, min of per-curve maxima]; if it is empty or a curve has fewer than
    two points, the result is unscorable (no extrapolation). Values are interpolated in log10 against loss within each
    curve's own range only.
    """
    clean = {}
    for k, pts in curves.items():
        pts = [(float(a), float(b)) for a, b in pts if math.isfinite(a) and math.isfinite(b) and b > 0]
        if len(pts) < 2:
            return {"scorable": False, "reason": f"curve {k} has fewer than two finite points", "spread": None}
        clean[k] = sorted(pts)
    lo = max(p[0][0] for p in clean.values())
    hi = min(p[-1][0] for p in clean.values())
    if not lo < hi:
        return {"scorable": False, "reason": f"no common loss support (lo {lo:.4f} >= hi {hi:.4f})", "spread": None, "lo": lo, "hi": hi}
    grid = np.linspace(lo, hi, n_grid)
    logs = []
    for pts in clean.values():
        xs = np.array([p[0] for p in pts])
        ys = np.log10(np.array([p[1] for p in pts]))
        assert xs.min() <= grid.min() and xs.max() >= grid.max()
        logs.append(np.interp(grid, xs, ys))
    logs = np.array(logs)
    return {"scorable": True, "spread": float(10 ** np.max(logs.max(0) - logs.min(0))), "lo": float(lo), "hi": float(hi), "n_curves": len(clean)}
