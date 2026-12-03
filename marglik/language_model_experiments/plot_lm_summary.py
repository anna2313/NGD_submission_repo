import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "AdamW": "#1f77b4",
    "ReAdamW": "#1f77b4",
    "EFAdamW": "#d62728",
    "EFAdamWBatchScaled": "#ff7f0e",
    "EFAdamWNormMatched": "#2ca02c",
    "EFAdamWAlphaMixed": "#9467bd",
    "EFAdamWAlphaZero": "#8c564b",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Plot language-model optimizer diagnostics.")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--output-dir", default="review_outputs/language_model_experiments")
    parser.add_argument("--name", default="lm_summary")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Restrict CSVs and plots to one learning rate, useful for paper-facing figures.",
    )
    parser.add_argument("--allow-failed", action="store_true", help="Ignore failed run JSONs instead of raising.")
    parser.add_argument(
        "--selected-test-plan",
        default=None,
        help="Optionally write official-test reruns for validation-selected cells.",
    )
    parser.add_argument(
        "--selected-test-output-dir",
        default="language_model_experiments/results/lm_wikitext2_selected_test",
    )
    return parser.parse_args()


def load_runs(results_dir: Path, *, allow_failed: bool):
    runs = []
    failed = []
    for path in sorted(results_dir.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "ok":
            failed.append((path, payload))
            continue
        if not payload.get("probe_metrics"):
            continue
        payload["_path"] = str(path)
        runs.append(payload)
    if failed and not allow_failed:
        failed_paths = "\n".join(f"  - {path}: {payload.get('error_type', 'unknown')}" for path, payload in failed[:10])
        extra = "" if len(failed) <= 10 else f"\n  ... {len(failed) - 10} more"
        raise ValueError(
            f"Found {len(failed)} failed run JSON(s) under {results_dir}. "
            f"Use --allow-failed only for partial debugging plots.\n{failed_paths}{extra}"
        )
    if not runs:
        raise ValueError(f"No successful runs with probe_metrics found under {results_dir}")
    return runs


def filter_runs(runs, *, learning_rate: float | None):
    if learning_rate is None:
        return runs
    filtered = [
        run for run in runs
        if abs(float(run["config"]["learning_rate"]) - learning_rate) < 1e-12
    ]
    if not filtered:
        raise ValueError(f"No successful runs found for learning_rate={learning_rate:g}")
    return filtered


def write_summary_csv(runs, output_path: Path):
    fields = [
        "path",
        "optimizer",
        "learning_rate",
        "fisher_alpha",
        "seed",
        "validation_loss",
        "validation_perplexity",
        "test_loss",
        "test_perplexity",
        "runtime_seconds",
        "relative_error_to_predicted_batch_target",
        "relative_error_to_efim_target",
        "denominator_to_efim_ratio",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            cfg = run["config"]
            summary = run["summary"]
            writer.writerow({
                "path": run["_path"],
                "optimizer": cfg["optimizer_name"],
                "learning_rate": cfg["learning_rate"],
                "fisher_alpha": cfg.get("fisher_alpha"),
                "seed": cfg["seed"],
                "validation_loss": summary["validation_loss"],
                "validation_perplexity": summary["validation_perplexity"],
                "test_loss": summary.get("test_loss"),
                "test_perplexity": summary.get("test_perplexity"),
                "runtime_seconds": summary.get("runtime_seconds"),
                "relative_error_to_predicted_batch_target": summary.get("relative_error_to_predicted_batch_target"),
                "relative_error_to_efim_target": summary.get("relative_error_to_efim_target"),
                "denominator_to_efim_ratio": summary.get("denominator_to_efim_ratio"),
            })


def _finite(values):
    output = []
    for value in values:
        if value is not None and np.isfinite(float(value)):
            output.append(float(value))
    return np.asarray(output, dtype=float)


def aggregate_final_rows(runs):
    grouped = defaultdict(list)
    for run in runs:
        cfg = run["config"]
        grouped[
            (
                cfg["optimizer_name"],
                float(cfg["learning_rate"]),
                cfg.get("fisher_alpha"),
            )
        ].append(run)

    rows = []
    for (optimizer, learning_rate, fisher_alpha), group in sorted(grouped.items()):
        summaries = [run["summary"] for run in group]
        val_ppl = _finite(summary.get("validation_perplexity") for summary in summaries)
        test_ppl = _finite(summary.get("test_perplexity") for summary in summaries)
        runtime = _finite(summary.get("runtime_seconds") for summary in summaries)
        pred_err = _finite(summary.get("relative_error_to_predicted_batch_target") for summary in summaries)
        efim_err = _finite(summary.get("relative_error_to_efim_target") for summary in summaries)
        denom = _finite(summary.get("denominator_to_efim_ratio") for summary in summaries)
        rows.append(
            {
                "optimizer": optimizer,
                "paper_optimizer": paper_name(optimizer),
                "learning_rate": learning_rate,
                "fisher_alpha": "" if fisher_alpha is None else fisher_alpha,
                "n_runs": len(group),
                "mean_validation_perplexity": float(np.nanmean(val_ppl)) if len(val_ppl) else np.nan,
                "std_validation_perplexity": float(np.nanstd(val_ppl)) if len(val_ppl) else np.nan,
                "mean_test_perplexity": float(np.nanmean(test_ppl)) if len(test_ppl) else np.nan,
                "std_test_perplexity": float(np.nanstd(test_ppl)) if len(test_ppl) else np.nan,
                "mean_runtime_seconds": float(np.nanmean(runtime)) if len(runtime) else np.nan,
                "std_runtime_seconds": float(np.nanstd(runtime)) if len(runtime) else np.nan,
                "mean_relative_error_to_predicted_batch_target": float(np.nanmean(pred_err)) if len(pred_err) else np.nan,
                "mean_relative_error_to_efim_target": float(np.nanmean(efim_err)) if len(efim_err) else np.nan,
                "mean_denominator_to_efim_ratio": float(np.nanmean(denom)) if len(denom) else np.nan,
            }
        )
    return rows


def best_rows_by_validation(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["optimizer"]].append(row)
    best = []
    for optimizer, candidates in grouped.items():
        candidates = [
            row for row in candidates
            if np.isfinite(row["mean_validation_perplexity"])
        ]
        if not candidates:
            continue
        best.append(min(candidates, key=lambda row: (row["mean_validation_perplexity"], row["std_validation_perplexity"])))
    order = {name: idx for idx, name in enumerate(COLORS)}
    best.sort(key=lambda row: order.get(row["optimizer"], 999))
    return best


def write_rows_csv(rows, output_path: Path):
    if not rows:
        return
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _replace_command_option(command, option, value):
    rewritten = []
    index = 0
    while index < len(command):
        if command[index] == option:
            index += 2
            continue
        rewritten.append(command[index])
        index += 1
    rewritten.extend([option, str(value)])
    return rewritten


def write_selected_test_plan(path, runs, best_rows, output_dir):
    selected = {
        (
            row["optimizer"],
            float(row["learning_rate"]),
            row.get("fisher_alpha", ""),
        )
        for row in best_rows
    }
    commands = []
    seen = set()
    for run in runs:
        config = run["config"]
        key = (
            config["optimizer_name"],
            float(config["learning_rate"]),
            "" if config.get("fisher_alpha") is None else config["fisher_alpha"],
        )
        seed_key = (*key, config["seed"])
        if key not in selected or seed_key in seen:
            continue
        seen.add(seed_key)
        if not run.get("command"):
            raise ValueError(
                f"{run['_path']} has no captured command; rerun the validation "
                "grid before generating the selected-test plan."
            )
        command = _replace_command_option(
            list(run["command"]), "--output_dir", output_dir
        )
        if "--evaluate_test" not in command:
            command.append("--evaluate_test")
        commands.append(command)
    if not commands:
        raise ValueError("No validation-selected commands were available")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "suite": {
                    "name": "lm_wikitext2_selected_test",
                    "description": (
                        "Official-test evaluation for configurations selected "
                        "only by mean validation perplexity."
                    ),
                },
                "n_commands": len(commands),
                "commands": commands,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def write_series_csv(runs, output_path: Path):
    fields = [
        "path",
        "optimizer",
        "paper_optimizer",
        "learning_rate",
        "seed",
        "step",
        "train_loss",
        "validation_loss",
        "validation_perplexity",
        "relative_error_to_predicted_batch_target",
        "relative_error_to_efim_target",
        "denominator_to_efim_ratio",
        "denominator_to_predicted_batch_ratio",
        "cosine_to_predicted_batch_target",
        "cosine_to_efim_target",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            cfg = run["config"]
            for point in run["probe_metrics"]:
                writer.writerow({
                    "path": run["_path"],
                    "optimizer": cfg["optimizer_name"],
                    "paper_optimizer": paper_name(cfg["optimizer_name"]),
                    "learning_rate": cfg["learning_rate"],
                    "seed": cfg["seed"],
                    "step": point["step"],
                    "train_loss": point.get("train_loss"),
                    "validation_loss": point.get("validation_loss"),
                    "validation_perplexity": point.get("validation_perplexity"),
                    "relative_error_to_predicted_batch_target": point.get("relative_error_to_predicted_batch_target"),
                    "relative_error_to_efim_target": point.get("relative_error_to_efim_target"),
                    "denominator_to_efim_ratio": point.get("denominator_to_efim_ratio"),
                    "denominator_to_predicted_batch_ratio": point.get("denominator_to_predicted_batch_ratio"),
                    "cosine_to_predicted_batch_target": point.get("cosine_to_predicted_batch_target"),
                    "cosine_to_efim_target": point.get("cosine_to_efim_target"),
                })


def aggregate_series(runs, metric: str):
    grouped = defaultdict(list)
    for run in runs:
        cfg = run["config"]
        key = (cfg["optimizer_name"], float(cfg["learning_rate"]))
        series = [(point["step"], point[metric]) for point in run["probe_metrics"] if metric in point]
        grouped[key].append(series)
    aggregated = {}
    for key, series_list in grouped.items():
        common_steps = sorted(set.intersection(*[set(step for step, _ in series) for series in series_list]))
        rows = []
        for step in common_steps:
            values = []
            for series in series_list:
                value_by_step = dict(series)
                values.append(value_by_step[step])
            rows.append((step, float(np.mean(values)), float(np.std(values))))
        aggregated[key] = rows
    return aggregated


def plot(runs, output_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), constrained_layout=False)
    panels = [
        ("validation_perplexity", "Validation perplexity"),
        ("target_errors", "Rel. target error"),
        ("denominator_to_efim_ratio", "Denominator / eFIM denominator"),
    ]
    for ax, (metric, ylabel) in zip(axes, panels):
        if metric == "target_errors":
            plot_target_errors(ax, runs)
        else:
            plot_metric(ax, runs, metric)
        ax.set_xlabel("Step")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
    handles = []
    labels = []
    for ax in axes:
        ax_handles, ax_labels = ax.get_legend_handles_labels()
        for handle, label in zip(ax_handles, ax_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
        ax.legend().remove()
    ncol = 3 if len(labels) > 12 else 4
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=ncol,
        fontsize=6.5,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.25 if len(labels) > 12 else 0.18, 1, 1))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_metric(ax, runs, metric: str):
    for (optimizer, lr), rows in sorted(aggregate_series(runs, metric).items()):
        if not rows:
            continue
        label = paper_name(optimizer)
        steps = [row[0] for row in rows]
        means = np.array([row[1] for row in rows])
        stds = np.array([row[2] for row in rows])
        color = COLORS.get(optimizer, None)
        ax.plot(steps, means, label=label, color=color)
        if len(rows) > 1:
            ax.fill_between(steps, means - stds, means + stds, color=color, alpha=0.12)


def plot_target_errors(ax, runs):
    metrics = [
        ("relative_error_to_predicted_batch_target", "predicted", "-"),
        ("relative_error_to_efim_target", "eFIM", "--"),
    ]
    for metric, target_label, linestyle in metrics:
        for (optimizer, lr), rows in sorted(aggregate_series(runs, metric).items()):
            if not rows:
                continue
            label = f"{paper_name(optimizer)} vs {target_label}"
            steps = [row[0] for row in rows]
            means = np.array([row[1] for row in rows])
            color = COLORS.get(optimizer, None)
            ax.plot(steps, means, label=label, color=color, linestyle=linestyle)


def paper_name(optimizer: str) -> str:
    if optimizer == "ReAdamW":
        return "AdamW"
    if optimizer == "EFAdamWAlphaZero":
        return "momentum-squared α=0"
    return optimizer


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(results_dir, allow_failed=args.allow_failed)
    runs = filter_runs(runs, learning_rate=args.learning_rate)
    write_summary_csv(runs, output_dir / f"{args.name}.csv")
    final_rows = aggregate_final_rows(runs)
    write_rows_csv(final_rows, output_dir / f"{args.name}_all_lrs.csv")
    best_rows = best_rows_by_validation(final_rows)
    write_rows_csv(best_rows, output_dir / f"{args.name}_best_lr.csv")
    if args.selected_test_plan:
        write_selected_test_plan(
            args.selected_test_plan,
            runs,
            best_rows,
            args.selected_test_output_dir,
        )
    write_series_csv(runs, output_dir / f"{args.name}_series.csv")
    plot(runs, output_dir / f"{args.name}.png")
    print(
        "Wrote "
        f"{output_dir / f'{args.name}.csv'}, "
        f"{output_dir / f'{args.name}_series.csv'}, and "
        f"{output_dir / f'{args.name}.png'}"
    )
    if args.selected_test_plan:
        print(f"Selected-test plan: {args.selected_test_plan}")


if __name__ == "__main__":
    main()
