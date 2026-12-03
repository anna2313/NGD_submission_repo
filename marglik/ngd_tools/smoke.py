import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PYTEST_TARGETS = [
    "test_fisher_targets.py",
    "test_synthetic_experiments.py",
    "test_sweep_plan.py",
]

EXCLUDED_COMPILE_DIRS = {
    ".git",
    ".venv",
    ".conda-ngd",
    ".conda-pkgs",
    "__pycache__",
    "asdl_master",
    "not_needed",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run safe local smoke checks for NGD.")
    parser.add_argument(
        "--level",
        choices=["quick", "extended"],
        default="quick",
        help="quick runs syntax checks, focused pytest targets, and tiny synthetic runs; extended also builds plots.",
    )
    parser.add_argument("--device", default="cpu", help="Device passed to synthetic experiment commands.")
    parser.add_argument(
        "--output-dir",
        default="review_outputs/smoke",
        help="Ignored directory used for generated smoke outputs.",
    )
    parser.add_argument(
        "--skip-pytest",
        action="store_true",
        help="Skip pytest targets. Useful before pytest is installed.",
    )
    parser.add_argument(
        "--skip-synthetic-runs",
        action="store_true",
        help="Skip the tiny end-to-end synthetic runner checks.",
    )
    return parser.parse_args()


def run(command, env=None):
    printable = " ".join(str(part) for part in command)
    print(f"+ {printable}", flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


def project_env():
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def python_files():
    files = []
    for path in PROJECT_ROOT.rglob("*.py"):
        if any(part in EXCLUDED_COMPILE_DIRS for part in path.relative_to(PROJECT_ROOT).parts):
            continue
        files.append(str(path.relative_to(PROJECT_ROOT)))
    return sorted(files)


def run_compile_check():
    files = python_files()
    for file_name in files:
        path = PROJECT_ROOT / file_name
        source = path.read_text()
        compile(source, str(path), "exec")
    print(f"Compiled {len(files)} Python files without writing bytecode.", flush=True)


def run_pytest():
    if importlib.util.find_spec("pytest") is None:
        raise RuntimeError(
            "pytest is not installed. Install dev dependencies with "
            "`uv sync --extra dev`, or rerun with `--skip-pytest`."
        )
    run([sys.executable, "-m", "pytest", *PYTEST_TARGETS], env=project_env())


def run_tiny_synthetic_matrix(output_dir, device):
    cases = [
        ("linear_regression", "Adam", 1, 0.01),
        ("linear_regression", "ReAdam", 8, 0.0),
        ("linear_regression", "EFAdam", 8, 0.0),
        ("sine_regression", "ReAdam", 4, 0.01),
        ("logistic_regression", "EFAdam", 4, 0.01),
        ("sine_classification", "Adam", 1, 0.01),
    ]
    for run_id, (task, optimizer, batch_size, learning_rate) in enumerate(cases):
        task_dir = output_dir / task
        command = [
            sys.executable,
            "synthetic_experiments/runner.py",
            "--task",
            task,
            "--optimizer_name",
            optimizer,
            "--beta2",
            "0.9",
            "--batch_size",
            str(batch_size),
            "--number_of_datapoints",
            "8",
            "--number_of_test_points",
            "8",
            "--epochs",
            "1",
            "--learning_rate",
            str(learning_rate),
            "--hidden_dim",
            "4",
            "--fisher_save_period",
            "1",
            "--run_id",
            str(run_id),
            "--torch_seed",
            "0",
            "--np_seed",
            "0",
            "--random_seed",
            "0",
            "--device",
            device,
            "--output_dir",
            str(task_dir),
            "--probe_batch_sizes",
            "1",
            str(batch_size),
            "8",
        ]
        run(command, env=project_env())


def run_extended_review_bundle(output_dir, device):
    command = [
        sys.executable,
        "synthetic_experiments/make_review_outputs.py",
        "--clean",
        "--output-dir",
        str(output_dir),
        "--tasks",
        "linear_regression",
        "sine_classification",
        "--optimizers",
        "ReAdam",
        "EFAdam",
        "--beta2",
        "0.9",
        "0.99",
        "--batch-size",
        "1",
        "6",
        "--seeds",
        "0",
        "--number-of-datapoints",
        "12",
        "--number-of-test-points",
        "12",
        "--epochs",
        "2",
        "--fisher-save-period",
        "1",
        "--hidden-dim",
        "4",
        "--learning-rate",
        "0.01",
        "--probe-batch-size",
        "1",
        "6",
        "12",
        "--device",
        device,
    ]
    run(command, env=project_env())


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)

    print("== Syntax check ==", flush=True)
    run_compile_check()

    if not args.skip_pytest:
        print("== Focused pytest checks ==", flush=True)
        try:
            run_pytest()
        except RuntimeError as exc:
            print(f"Smoke check setup error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc

    if not args.skip_synthetic_runs:
        print("== Tiny synthetic end-to-end runs ==", flush=True)
        run_tiny_synthetic_matrix(output_dir / "tiny", args.device)

    if args.level == "extended":
        print("== Extended review bundle ==", flush=True)
        run_extended_review_bundle(output_dir / "extended", args.device)

    print("Smoke checks completed.", flush=True)


if __name__ == "__main__":
    main()
