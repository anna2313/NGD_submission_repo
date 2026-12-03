"""Summarize WikiText-2 alpha-mixture sweep results."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default="language_model_experiments/results")
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["lm_wikitext2_ablation", "lm_wikitext2_alpha_budget"],
    )
    parser.add_argument("--output-dir", default="review_outputs/language_model_experiments")
    parser.add_argument("--output-prefix", default="lm_wikitext2_alpha_summary")
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def alpha_value(payload):
    cfg = payload["config"]
    alpha = cfg.get("fisher_alpha")
    if alpha is not None:
        return float(alpha)
    optimizer = cfg.get("optimizer_name")
    if optimizer == "EFAdamWAlphaZero":
        return 0.0
    if optimizer == "EFAdamWAlphaMixed":
        return 1.0 / float(cfg["batch_size"])
    return None


def load_records(input_root: Path, suites: list[str], batch_size: int):
    records = []
    for suite in suites:
        for path in sorted((input_root / suite).glob("*/*/*.json")):
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
            if payload.get("status") != "ok":
                continue
            cfg = payload["config"]
            if cfg.get("dataset") != "wikitext2" or cfg.get("model") != "tiny_transformer":
                continue
            if cfg.get("optimizer_name") not in {"EFAdamWAlphaMixed", "EFAdamWAlphaZero"}:
                continue
            if int(cfg.get("batch_size", -1)) != batch_size:
                continue
            alpha = alpha_value(payload)
            if alpha is None:
                continue
            summary = payload["summary"]
            records.append(
                {
                    "suite": suite,
                    "optimizer": cfg["optimizer_name"],
                    "alpha": alpha,
                    "learning_rate": float(cfg["learning_rate"]),
                    "run_id": cfg.get("run_id"),
                    "seed": cfg.get("seed"),
                    "validation_perplexity": summary.get("validation_perplexity"),
                    "test_perplexity": summary.get("test_perplexity"),
                    "runtime_seconds": summary.get("runtime_seconds"),
                    "denominator_to_efim_ratio": summary.get("denominator_to_efim_ratio"),
                    "relative_error_to_predicted_batch_target": summary.get(
                        "relative_error_to_predicted_batch_target"
                    ),
                }
            )
    return records


def finite(records, key):
    values = [
        float(record[key])
        for record in records
        if record.get(key) is not None and np.isfinite(float(record[key]))
    ]
    return np.asarray(values, dtype=float)


def aggregate(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["alpha"], record["learning_rate"])].append(record)

    rows = []
    for (alpha, learning_rate), group in sorted(grouped.items()):
        val_ppl = finite(group, "validation_perplexity")
        test_ppl = finite(group, "test_perplexity")
        runtime = finite(group, "runtime_seconds")
        denom = finite(group, "denominator_to_efim_ratio")
        pred_err = finite(group, "relative_error_to_predicted_batch_target")
        rows.append(
            {
                "alpha": alpha,
                "learning_rate": learning_rate,
                "n_runs": len(group),
                "mean_validation_perplexity": float(np.mean(val_ppl)) if len(val_ppl) else np.nan,
                "std_validation_perplexity": float(np.std(val_ppl)) if len(val_ppl) else np.nan,
                "mean_test_perplexity": float(np.mean(test_ppl)) if len(test_ppl) else np.nan,
                "std_test_perplexity": float(np.std(test_ppl)) if len(test_ppl) else np.nan,
                "mean_runtime_seconds": float(np.mean(runtime)) if len(runtime) else np.nan,
                "mean_denominator_to_efim_ratio": float(np.mean(denom)) if len(denom) else np.nan,
                "mean_relative_error_to_predicted_batch_target": float(np.mean(pred_err)) if len(pred_err) else np.nan,
            }
        )
    return rows


def best_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["alpha"]].append(row)
    selected = []
    for _alpha, candidates in sorted(grouped.items()):
        candidates = [
            row for row in candidates if np.isfinite(row["mean_validation_perplexity"])
        ]
        if not candidates:
            continue
        candidates.sort(
            key=lambda row: (
                row["mean_validation_perplexity"],
                row["std_validation_perplexity"],
                -row["learning_rate"],
            )
        )
        selected.append(candidates[0])
    return selected


def completion_rows(rows):
    present = {round(row["alpha"], 12): row for row in rows}
    expected = [0.0, 1.0 / 256.0, 0.05, 0.25]
    output = []
    for alpha in expected:
        row = present.get(round(alpha, 12))
        output.append(
            {
                "alpha": alpha,
                "n_runs": 0 if row is None else row["n_runs"],
                "expected_credit_runs": 1 if alpha not in {0.0, 1.0 / 256.0} else 3,
                "has_any_result": row is not None,
            }
        )
    return output


def write_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(path: Path, rows):
    if not rows:
        return
    x = np.arange(len(rows))
    labels = [f"{row['alpha']:.4g}" for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), squeeze=False)
    panels = [
        ("mean_validation_perplexity", "Validation perplexity", None),
        ("mean_denominator_to_efim_ratio", "Denominator / eFIM denominator", 1.0),
        ("mean_relative_error_to_predicted_batch_target", "Rel. error vs predicted batch", None),
    ]
    for ax, (key, ylabel, reference) in zip(axes[0], panels):
        y = np.asarray([row.get(key, np.nan) for row in rows], dtype=float)
        yerr = None
        if key == "mean_validation_perplexity":
            yerr = np.asarray([row["std_validation_perplexity"] for row in rows], dtype=float)
        ax.bar(x, y, yerr=yerr, capsize=3, color="#9467bd")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Fisher mixture weight $\\alpha$")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.25)
        if reference is not None:
            ax.axhline(reference, color="black", linewidth=1, linestyle="--", alpha=0.7)
        for idx, row in enumerate(rows):
            if np.isfinite(y[idx]):
                ax.text(idx, y[idx], f"n={row['n_runs']}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    records = load_records(Path(args.input_root), args.suites, args.batch_size)
    rows = aggregate(records)
    selected = best_rows(rows)
    write_csv(output_dir / f"{args.output_prefix}_all_lrs.csv", rows)
    write_csv(output_dir / f"{args.output_prefix}_selected.csv", selected)
    write_csv(output_dir / f"{args.output_prefix}_completion.csv", completion_rows(selected))
    plot_summary(output_dir / f"{args.output_prefix}.png", selected)
    print(f"Loaded runs: {len(records)}")
    print(f"Aggregated alpha/LR rows: {len(rows)}")
    print(f"Selected alpha rows: {len(selected)}")
    print(f"Wrote: {output_dir / f'{args.output_prefix}.png'}")


if __name__ == "__main__":
    main()
