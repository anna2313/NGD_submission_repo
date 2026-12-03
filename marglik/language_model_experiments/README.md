# Language-Model Experiments

This directory contains byte-level WikiText-2 and WikiText-103 diagnostics.
All paper-facing numbers must be regenerated from the current code. The result
directories are git-ignored; existing local files are historical evidence only.

See `REPRODUCTION.md` for the cross-project rerun order and compute budget, and
`slurm/README.md` for cluster submission details.

## Smoke Test

Run the offline toy test first, then the dataset/GPU smoke on the target system:

```bash
uv run python language_model_experiments/write_sweep_plan.py \
  --suite lm_smoke --format json
uv run ngd-run-sweep \
  --plan language_model_experiments/plans/lm_smoke.json \
  --workers 1 --device cpu

uv run python language_model_experiments/write_sweep_plan.py \
  --suite lm_wikitext2_smoke --format json
uv run ngd-run-sweep \
  --plan language_model_experiments/plans/lm_wikitext2_smoke.json \
  --workers 1 --device cuda
```

The WikiText smoke verifies downloading/tokenization, CUDA, ASDL probes, and the
result schema. Cache datasets before requesting a restricted compute node if
the cluster blocks outbound network access.

## Required WikiText-2 Rerun

The canonical paper suite is `lm_wikitext2_baselines_v2`: 81 cells covering
ReAdamW, EFAdamW variants, the momentum-squared alpha=0 control, Lion, Signum,
AdaBelief, and AdaMomentum
over optimizer-specific learning-rate ladders and three seeds. It uses full,
non-overlapping validation evaluation and three independent Fisher probe
subsets. The LR grid does not evaluate the official test split.

This is the minimum rerun needed for the current byte-level diagnostic, not a
complete language-model validation. If its conclusions carry substantial
weight in the final paper, the highest-value addition is a small selected-
baseline check with standard BPE/token evaluation, or a checkpoint-level
signal-to-variance diagnostic. Expanding the full byte-level WT-103 grid is not
automatically stronger evidence.

```bash
uv run python language_model_experiments/write_sweep_plan.py \
  --suite lm_wikitext2_baselines_v2 --format json

uv run ngd-run-sweep \
  --plan language_model_experiments/plans/lm_wikitext2_baselines_v2.json \
  --workers 1 --device cuda --dry-run

mkdir -p logs
sbatch --partition=<gpu-partition> \
  --export=ALL,PLAN=language_model_experiments/plans/lm_wikitext2_baselines_v2.json \
  slurm/run_gpu_plan.sbatch
```

Keep `WORKERS=1` until memory has been measured. A 16-24 GB CUDA GPU is enough
for this suite. Previous runs suggest roughly 8-15 serial GPU-hours, depending
on the accelerator and the proportion of per-sample-Fisher cells.

Aggregate only after all 81 JSONs are successful:

```bash
uv run python language_model_experiments/plot_lm_summary.py \
  --results-dir language_model_experiments/results/lm_wikitext2_baselines_v2 \
  --output-dir review_outputs/language_model_experiments \
  --name lm_wikitext2_baselines_v2_reproduced \
  --selected-test-plan \
  language_model_experiments/plans/lm_wikitext2_selected_test.json

uv run ngd-run-sweep \
  --plan language_model_experiments/plans/lm_wikitext2_selected_test.json \
  --workers 1 --device cuda --dry-run
```

Select learning rates by mean validation perplexity across seeds, then run the
generated plan once to obtain report-only test values. All perplexities are per
byte. Do not combine this namespace with the older `lm_wikitext2_ablation` or
`lm_wikitext2_baselines` outputs.

WikiText-2 files are checked against pinned SHA-256 digests before training,
and each result records the observed dataset hashes, exact command, Git
revision, environment, and accelerator metadata. A mismatched cache must be
quarantined rather than accepted as another version of the same suite.

## Optional WikiText-103 Scale Check

WikiText-103 is gated because it is substantially more expensive and remains a
byte-level diagnostic rather than a standard word/BPE benchmark:

```bash
uv run python language_model_experiments/write_sweep_plan.py \
  --suite lm_wt103_midscale_pilot --format json
uv run python language_model_experiments/write_sweep_plan.py \
  --suite lm_wt103_midscale_gate --format json
uv run python language_model_experiments/write_sweep_plan.py \
  --suite lm_wt103_endpoint_staged --format json
```

Run these in that order. Inspect peak memory, throughput, training curves, full
evaluation, and optimizer configuration after each stage. The 26M-parameter
configuration previously used about 21 GB VRAM and 2.1-2.5 L40S hours per
15,000-step cell. Prefer a 40-48 GB GPU for the first reproduction. The complete
50-cell staged plan is about 110-130 L40S GPU-hours and is optional.

## Result Schema And Resumption

Each successful run writes one JSON containing `config`, `summary`,
`probe_metrics`, `command`, `provenance`, and `status: "ok"`. Failed runs
contain `status: "error"` and exception metadata. `ngd-run-sweep` skips an
existing output path, so remove or quarantine malformed partial files before
resubmitting the same plan.

## Other Suites

The writer retains older diagnostic, batch-size, alpha, and credit-saving suites
for targeted follow-up work. They are not part of the minimum paper
reproduction. Generate them only for a specific question documented in
`REPRODUCTION.md`; do not silently substitute them for the v2 paper suite.
