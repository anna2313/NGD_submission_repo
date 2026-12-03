import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from synthetic_experiments.write_sweep_plan import SUITES, expand_suite


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a benchmarked subset of a synthetic sweep and record timing metadata."
    )
    parser.add_argument("--suite", choices=sorted(SUITES), default="pilot")
    parser.add_argument("--limit", type=int, default=12, help="Maximum number of commands to run.")
    parser.add_argument("--workers", type=int, default=1, help="Number of subprocesses to run concurrently.")
    parser.add_argument("--device", default="cpu", help="Override --device for each run.")
    parser.add_argument(
        "--output-dir",
        default="review_outputs/benchmarks/pilot",
        help="Ignored directory for benchmark run outputs and summary JSON.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the selected commands without running them.")
    return parser.parse_args()


def replace_arg(command, name, values):
    values = [str(value) for value in values]
    if name not in command:
        return [*command, name, *values]
    index = command.index(name)
    end = index + 2
    while end < len(command) and not command[end].startswith("--"):
        end += 1
    return [*command[: index + 1], *values, *command[end:]]


def prepare_command(command, output_dir, device):
    prepared = [sys.executable if part == "python" else part for part in command]
    prepared = replace_arg(prepared, "--device", [device])
    prepared = replace_arg(prepared, "--output_dir", [str(output_dir)])
    return prepared


def run_one(index, command):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    start = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    elapsed = time.perf_counter() - start
    return {
        "index": index,
        "returncode": completed.returncode,
        "elapsed_seconds": elapsed,
        "command": command,
        "output_tail": completed.stdout[-4000:],
    }


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    runs_dir = output_dir / "runs"
    suite = SUITES[args.suite]
    commands = expand_suite(suite)[: args.limit]
    prepared_commands = [
        prepare_command(command, runs_dir / f"job_{index:04d}", args.device)
        for index, command in enumerate(commands)
    ]

    if args.dry_run:
        for command in prepared_commands:
            print(" ".join(str(part) for part in command))
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(run_one, index, command)
            for index, command in enumerate(prepared_commands)
        ]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            status = "ok" if result["returncode"] == 0 else f"failed:{result['returncode']}"
            print(
                f"[{result['index'] + 1}/{len(prepared_commands)}] "
                f"{status} {result['elapsed_seconds']:.2f}s",
                flush=True,
            )

    wall_seconds = time.perf_counter() - started
    results.sort(key=lambda item: item["index"])
    successful = [item for item in results if item["returncode"] == 0]
    failed = [item for item in results if item["returncode"] != 0]
    summary = {
        "suite": args.suite,
        "suite_description": suite.description,
        "limit": args.limit,
        "workers": args.workers,
        "device": args.device,
        "wall_seconds": wall_seconds,
        "successful_runs": len(successful),
        "failed_runs": len(failed),
        "mean_success_seconds": (
            sum(item["elapsed_seconds"] for item in successful) / len(successful)
            if successful
            else None
        ),
        "results": results,
    }
    summary_path = output_dir / "benchmark_summary.json"
    with open(summary_path, "w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Wrote benchmark summary: {summary_path}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
