import argparse
import json
import shlex
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNNER = PROJECT_ROOT / "language_model_experiments" / "runner.py"
CORRECTED_VARIANTS = {"EFAdamWNormMatched", "EFAdamWAlphaMixed", "EFAdamWAlphaZero"}


@dataclass(frozen=True)
class SweepSuite:
    name: str
    description: str
    dataset: str
    model: str
    optimizers: list[str]
    learning_rates: list[float]
    seeds: list[int]
    batch_size: int
    max_steps: int
    context_length: int
    n_layers: int
    n_heads: int
    d_model: int
    beta2: float
    weight_decay: float
    probe_interval: int
    fisher_subset_size: int
    fisher_eval_batch_size: int
    fisher_backend: str
    max_train_sequences: int | None
    max_eval_sequences: int | None
    max_eval_batches: int | None
    fisher_alphas: list[float | None] = (None,)
    fixed_runs: list[dict] | None = None
    lr_schedule: str = "constant"
    warmup_steps: int = 0
    grad_clip: float = 0.0
    random_sequence_loader: bool = False
    fisher_probe_subsets: int = 3


SUITES = {
    "lm_smoke": SweepSuite(
        name="lm_smoke",
        description="Offline toy-text end-to-end smoke test for the LM runner and JSON schema.",
        dataset="toy_text",
        model="tiny_transformer",
        optimizers=["ReAdamW"],
        learning_rates=[1e-3],
        seeds=[0],
        batch_size=4,
        max_steps=4,
        context_length=16,
        n_layers=1,
        n_heads=1,
        d_model=32,
        beta2=0.999,
        weight_decay=0.0,
        probe_interval=2,
        fisher_subset_size=4,
        fisher_eval_batch_size=2,
        fisher_backend="auto",
        max_train_sequences=64,
        max_eval_sequences=16,
        max_eval_batches=2,
    ),
    "lm_wikitext2_diagnostic": SweepSuite(
        name="lm_wikitext2_diagnostic",
        description="Paper-facing WikiText-2 ReAdamW diagnostic probes.",
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=["ReAdamW"],
        learning_rates=[3e-4, 1e-3],
        seeds=[0, 1, 2],
        batch_size=256,
        max_steps=2_500,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=250,
        fisher_subset_size=128,
        fisher_eval_batch_size=16,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=20,
    ),
    "lm_wikitext2_smoke": SweepSuite(
        name="lm_wikitext2_smoke",
        description="Small WikiText-2 smoke test for dataset download, ASDL probes, and JSON schema.",
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=["ReAdamW"],
        learning_rates=[1e-3],
        seeds=[0],
        batch_size=4,
        max_steps=4,
        context_length=32,
        n_layers=1,
        n_heads=1,
        d_model=32,
        beta2=0.999,
        weight_decay=0.0,
        probe_interval=2,
        fisher_subset_size=8,
        fisher_eval_batch_size=4,
        fisher_backend="auto",
        max_train_sequences=128,
        max_eval_sequences=32,
        max_eval_batches=2,
    ),
    "lm_wikitext2_ablation": SweepSuite(
        name="lm_wikitext2_ablation",
        description="Main WikiText-2 optimizer ablation for AdamW and EFAdamW variants.",
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[
            "ReAdamW",
            "EFAdamW",
            "EFAdamWNormMatched",
            "EFAdamWAlphaMixed",
            "EFAdamWAlphaZero",
        ],
        learning_rates=[1e-4, 3e-4, 1e-3],
        seeds=[0, 1, 2],
        batch_size=256,
        max_steps=2_500,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=250,
        fisher_subset_size=128,
        fisher_eval_batch_size=16,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=20,
    ),
    "lm_wikitext2_ablation_pilot": SweepSuite(
        name="lm_wikitext2_ablation_pilot",
        description="Short same-model WikiText-2 optimizer-ablation pilot before the full 45-run grid.",
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[
            "ReAdamW",
            "EFAdamW",
            "EFAdamWNormMatched",
            "EFAdamWAlphaMixed",
            "EFAdamWAlphaZero",
        ],
        learning_rates=[3e-4],
        seeds=[0],
        batch_size=256,
        max_steps=200,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=100,
        fisher_subset_size=64,
        fisher_eval_batch_size=8,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=5,
    ),
    "lm_wikitext2_ablation_batch512_pilot": SweepSuite(
        name="lm_wikitext2_ablation_batch512_pilot",
        description=(
            "Token-matched batch-512 throughput pilot for the WikiText-2 optimizer ablation."
        ),
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[
            "ReAdamW",
            "EFAdamWNormMatched",
            "EFAdamWAlphaMixed",
            "EFAdamWAlphaZero",
        ],
        learning_rates=[3e-4],
        seeds=[0],
        batch_size=512,
        max_steps=100,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=50,
        fisher_subset_size=128,
        fisher_eval_batch_size=32,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=5,
    ),
    "lm_wikitext2_corrected_variants_lr3e4": SweepSuite(
        name="lm_wikitext2_corrected_variants_lr3e4",
        description=(
            "Targeted WikiText-2 run for corrected EFAdamW variants at lr 3e-4 "
            "while the full ablation grid is still running."
        ),
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[
            "EFAdamWNormMatched",
            "EFAdamWAlphaMixed",
            "EFAdamWAlphaZero",
        ],
        learning_rates=[3e-4],
        seeds=[0, 1, 2],
        batch_size=256,
        max_steps=2_500,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=250,
        fisher_subset_size=128,
        fisher_eval_batch_size=16,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=20,
    ),
    "lm_wikitext2_ablation_smallmodel": SweepSuite(
        name="lm_wikitext2_ablation_smallmodel",
        description="Cheaper WikiText-2 ablation if full EFAdamW is too expensive.",
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[
            "ReAdamW",
            "EFAdamW",
            "EFAdamWNormMatched",
            "EFAdamWAlphaMixed",
            "EFAdamWAlphaZero",
        ],
        learning_rates=[1e-4, 3e-4, 1e-3],
        seeds=[0, 1, 2],
        batch_size=32,
        max_steps=10_000,
        context_length=64,
        n_layers=2,
        n_heads=2,
        d_model=128,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=1000,
        fisher_subset_size=64,
        fisher_eval_batch_size=8,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=20,
    ),
    "lm_tinystories_smoke": SweepSuite(
        name="lm_tinystories_smoke",
        description="Reserved TinyStories pilot suite; runner support should be added before use.",
        dataset="toy_text",
        model="tiny_transformer",
        optimizers=["ReAdamW"],
        learning_rates=[3e-4, 1e-3],
        seeds=[0],
        batch_size=8,
        max_steps=20,
        context_length=32,
        n_layers=1,
        n_heads=2,
        d_model=64,
        beta2=0.999,
        weight_decay=0.0,
        probe_interval=10,
        fisher_subset_size=8,
        fisher_eval_batch_size=4,
        fisher_backend="auto",
        max_train_sequences=128,
        max_eval_sequences=32,
        max_eval_batches=2,
    ),
    "lm_wikitext2_batch128": SweepSuite(
        name="lm_wikitext2_batch128",
        description=(
            "WikiText-2 batch-size sweep point at batch 128 for AdamW and corrected EFAdamW variants. "
            "Tests whether target/scale corrections remain stable as the batch-size "
            "dependent Adam target changes."
        ),
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[
            "ReAdamW",
            "EFAdamW",
            "EFAdamWNormMatched",
            "EFAdamWAlphaMixed",
            "EFAdamWAlphaZero",
        ],
        learning_rates=[3e-4, 1e-3],
        seeds=[0, 1, 2],
        batch_size=128,
        max_steps=5_000,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=250,
        fisher_subset_size=128,
        fisher_eval_batch_size=32,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=20,
    ),
    "lm_wikitext2_batch512": SweepSuite(
        name="lm_wikitext2_batch512",
        description=(
            "WikiText-2 batch-size sweep point at batch 512 for AdamW and corrected EFAdamW variants. "
            "Together with the existing batch-256 ablation and batch-128 point, this tests "
            "optimizer behavior across batch sizes at roughly matched token budget."
        ),
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[
            "ReAdamW",
            "EFAdamW",
            "EFAdamWNormMatched",
            "EFAdamWAlphaMixed",
            "EFAdamWAlphaZero",
        ],
        learning_rates=[3e-4, 1e-3],
        seeds=[0, 1, 2],
        batch_size=512,
        max_steps=1_250,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=250,
        fisher_subset_size=128,
        fisher_eval_batch_size=32,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=20,
    ),
    "lm_wikitext2_alpha_sweep": SweepSuite(
        name="lm_wikitext2_alpha_sweep",
        description=(
            "WikiText-2 alpha-mixture sweep for EFAdamWAlphaMixed. The alpha "
            "values directly vary the Fisher weight in alpha * F_emp + "
            "(1-alpha) * m_hat^2."
        ),
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=["EFAdamWAlphaMixed"],
        learning_rates=[3e-4, 1e-3],
        seeds=[0, 1, 2],
        batch_size=256,
        max_steps=2_500,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=250,
        fisher_subset_size=128,
        fisher_eval_batch_size=16,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=20,
        fisher_alphas=[0.0, 1.0 / 256.0, 0.01, 0.05, 0.1, 0.25],
    ),
    "lm_wikitext2_final_seeds": SweepSuite(
        name="lm_wikitext2_final_seeds",
        description=(
            "WikiText-2 final-seed confirmation for validation-selected headline "
            "configs. Run after the exploratory grid to reduce seed uncertainty."
        ),
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[
            "ReAdamW",
            "EFAdamW",
            "EFAdamWNormMatched",
            "EFAdamWAlphaMixed",
            "EFAdamWAlphaZero",
        ],
        learning_rates=[3e-4, 1e-3],
        seeds=[0, 1, 2, 3, 4, 5, 6, 7],
        batch_size=256,
        max_steps=2_500,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=250,
        fisher_subset_size=128,
        fisher_eval_batch_size=16,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=20,
    ),
    "lm_wikitext2_batch512_budget": SweepSuite(
        name="lm_wikitext2_batch512_budget",
        description=(
            "Budget WikiText-2 batch-size follow-up at batch 512. Uses selected "
            "LRs from the existing batch-256 grid; combine with "
            "lm_wikitext2_ablation for batch 256."
        ),
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[],
        learning_rates=[],
        seeds=[],
        batch_size=512,
        max_steps=1_250,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=250,
        fisher_subset_size=128,
        fisher_eval_batch_size=32,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=20,
        fixed_runs=[
            {"optimizer": "ReAdamW", "learning_rate": 1e-3, "seed": seed}
            for seed in [0, 1, 2]
        ]
        + [
            {"optimizer": "EFAdamW", "learning_rate": 1e-3, "seed": seed}
            for seed in [0, 1, 2]
        ]
        + [
            {"optimizer": "EFAdamWNormMatched", "learning_rate": 1e-3, "seed": seed}
            for seed in [0, 1, 2]
        ]
        + [
            {"optimizer": "EFAdamWAlphaMixed", "learning_rate": 1e-3, "seed": seed}
            for seed in [0, 1, 2]
        ]
        + [
            {"optimizer": "EFAdamWAlphaZero", "learning_rate": 3e-4, "seed": seed}
            for seed in [0, 1, 2]
        ],
    ),
    "lm_wikitext2_alpha_budget": SweepSuite(
        name="lm_wikitext2_alpha_budget",
        description=(
            "Budget WikiText-2 alpha sweep for EFAdamWAlphaMixed at batch 256 "
            "and lr 1e-3. Uses three seeds and four alpha values."
        ),
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[],
        learning_rates=[],
        seeds=[],
        batch_size=256,
        max_steps=2_500,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=250,
        fisher_subset_size=128,
        fisher_eval_batch_size=16,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=20,
        fixed_runs=[
            {
                "optimizer": "EFAdamWAlphaMixed",
                "learning_rate": 1e-3,
                "seed": seed,
                "fisher_alpha": alpha,
            }
            for alpha in [0.0, 1.0 / 256.0, 0.05, 0.25]
            for seed in [0, 1, 2]
        ],
    ),
    "lm_wikitext2_batch512_credit": SweepSuite(
        name="lm_wikitext2_batch512_budget",
        description=(
            "Credit-saver WikiText-2 batch-512 patch. Lands in "
            "lm_wikitext2_batch512_budget and runs one seed per selected "
            "optimizer/LR cell."
        ),
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[],
        learning_rates=[],
        seeds=[],
        batch_size=512,
        max_steps=1_250,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=250,
        fisher_subset_size=128,
        fisher_eval_batch_size=32,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=20,
        fixed_runs=[
            {"optimizer": "ReAdamW", "learning_rate": 1e-3, "seed": 0, "run_id": 0},
            {"optimizer": "EFAdamW", "learning_rate": 1e-3, "seed": 0, "run_id": 3},
            {"optimizer": "EFAdamWNormMatched", "learning_rate": 1e-3, "seed": 0, "run_id": 6},
            {"optimizer": "EFAdamWAlphaMixed", "learning_rate": 1e-3, "seed": 0, "run_id": 9},
            {"optimizer": "EFAdamWAlphaZero", "learning_rate": 3e-4, "seed": 0, "run_id": 12},
        ],
    ),
    "lm_wikitext2_alpha_credit": SweepSuite(
        name="lm_wikitext2_alpha_budget",
        description=(
            "Credit-saver WikiText-2 alpha patch: one seed for the missing "
            "alpha 0.05 and 0.25 probes, landing in lm_wikitext2_alpha_budget."
        ),
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[],
        learning_rates=[],
        seeds=[],
        batch_size=256,
        max_steps=2_500,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=250,
        fisher_subset_size=128,
        fisher_eval_batch_size=16,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=20,
        fixed_runs=[
            {
                "optimizer": "EFAdamWAlphaMixed",
                "learning_rate": 1e-3,
                "seed": 0,
                "fisher_alpha": alpha,
                "run_id": run_id,
            }
            for run_id, alpha in [(6, 0.05), (9, 0.25)]
        ],
    ),
    "lm_wikitext2_baselines": SweepSuite(
        name="lm_wikitext2_baselines",
        description=(
            "Paper-facing baseline optimizers for the "
            "WikiText-2 tiny-Transformer setting: Lion, Signum, and AdaBelief "
            "with per-optimizer known-good grids (sign-based methods use 1/10 "
            "of the AdamW LR grid and 10x weight decay; AdaBelief uses the "
            "AdamW grid with eps 1e-16), plus AlphaZero re-timing cells with "
            "the fisher-free implementation. Matches the completed "
            "lm_wikitext2_ablation batch-256/2500-step settings."
        ),
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[],
        learning_rates=[],
        seeds=[],
        batch_size=256,
        max_steps=2_500,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=250,
        fisher_subset_size=128,
        fisher_eval_batch_size=16,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=20,
        fixed_runs=[
            {"optimizer": "LionW", "learning_rate": lr, "seed": seed, "beta2": 0.99, "weight_decay": 0.1}
            for lr in [1e-5, 3e-5, 1e-4]
            for seed in [0, 1, 2]
        ]
        + [
            {"optimizer": "SignumW", "learning_rate": lr, "seed": seed, "weight_decay": 0.1}
            for lr in [1e-5, 3e-5, 1e-4]
            for seed in [0, 1, 2]
        ]
        + [
            {"optimizer": "AdaBeliefW", "learning_rate": lr, "seed": seed, "eps": 1e-16}
            for lr in [1e-4, 3e-4, 1e-3]
            for seed in [0, 1, 2]
        ]
        + [
            {"optimizer": "EFAdamWAlphaZero", "learning_rate": 3e-4, "seed": seed}
            for seed in [0, 1, 2]
        ],
    ),
    "lm_wikitext2_baselines_v2": SweepSuite(
        name="lm_wikitext2_baselines_v2",
        description=(
            "WikiText-2 validation grid with non-overlapping full-validation "
            "evaluation, three independent Fisher probe subsets, three seeds, "
            "and optimizer-specific three-point LR ladders. Covers AdamW, the "
            "EFAdamW interventions, the momentum-squared alpha=0 control, Lion, "
            "Signum, AdaBelief, and AdaMomentum. Official-test evaluation is "
            "deferred to the generated validation-selected plan."
        ),
        dataset="wikitext2",
        model="tiny_transformer",
        optimizers=[],
        learning_rates=[],
        seeds=[],
        batch_size=256,
        max_steps=2_500,
        context_length=128,
        n_layers=4,
        n_heads=4,
        d_model=256,
        beta2=0.999,
        weight_decay=0.01,
        probe_interval=250,
        fisher_subset_size=128,
        fisher_eval_batch_size=16,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=None,
        fixed_runs=[
            {"optimizer": optimizer, "learning_rate": lr, "seed": seed}
            for optimizer, lrs in [
                ("ReAdamW", [1e-3, 3e-3]),
                ("EFAdamW", [1e-3, 3e-3]),
                ("EFAdamWNormMatched", [1e-3, 3e-3]),
                ("EFAdamWAlphaMixed", [1e-3, 3e-3]),
                ("EFAdamWAlphaZero", [3e-4, 1e-3]),
                ("AdaMomentumW", [3e-4, 1e-3, 3e-3]),
            ]
            for lr in lrs
            for seed in [0, 1, 2]
        ]
        + [
            {"optimizer": "LionW", "learning_rate": lr, "seed": seed, "beta2": 0.99, "weight_decay": 0.1}
            for lr in [1e-4, 3e-4]
            for seed in [0, 1, 2]
        ]
        + [
            {"optimizer": "SignumW", "learning_rate": lr, "seed": seed, "weight_decay": 0.1}
            for lr in [1e-4, 3e-4]
            for seed in [0, 1, 2]
        ]
        + [
            {"optimizer": "AdaBeliefW", "learning_rate": lr, "seed": seed, "eps": 1e-16}
            for lr in [1e-3, 3e-3]
            for seed in [0, 1, 2]
        ]
        + [
            {"optimizer": optimizer, "learning_rate": lr, "seed": seed, **extra}
            for optimizer, lr, extra in [
                ("ReAdamW", 3e-4, {}),
                ("EFAdamW", 3e-4, {}),
                ("EFAdamWNormMatched", 3e-4, {}),
                ("EFAdamWAlphaMixed", 3e-4, {}),
                ("EFAdamWAlphaZero", 1e-4, {}),
                ("LionW", 3e-5, {"beta2": 0.99, "weight_decay": 0.1}),
                ("SignumW", 3e-5, {"weight_decay": 0.1}),
                ("AdaBeliefW", 3e-4, {"eps": 1e-16}),
            ]
            for seed in [0, 1, 2]
        ],
    ),
    "lm_wt103_midscale_pilot": SweepSuite(
        name="lm_wt103_midscale_pilot",
        description=(
            "Throughput/stability pilot for the mid-scale WikiText-103 run: "
            "~26M-param byte-level decoder (8 layers, d_model 512, 8 heads, "
            "context 512), batch 128, warmup+cosine, grad clip 1.0. One seed, "
            "AdamW and the fisher-free AlphaZero, 2000 steps to measure "
            "tokens/sec and memory before launching the full grid."
        ),
        dataset="wikitext103",
        model="tiny_transformer",
        optimizers=[],
        learning_rates=[],
        seeds=[],
        batch_size=128,
        max_steps=2_000,
        context_length=512,
        n_layers=8,
        n_heads=8,
        d_model=512,
        beta2=0.95,
        weight_decay=0.01,
        probe_interval=1_000,
        fisher_subset_size=64,
        fisher_eval_batch_size=4,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=None,
        lr_schedule="cosine",
        warmup_steps=200,
        grad_clip=1.0,
        random_sequence_loader=True,
        fixed_runs=[
            {"optimizer": "AdamW", "learning_rate": 3e-4, "seed": 0},
            {"optimizer": "EFAdamWAlphaZero", "learning_rate": 3e-4, "seed": 0},
        ],
    ),
    "lm_wt103_midscale": SweepSuite(
        name="lm_wt103_midscale",
        description=(
            "Mid-scale WikiText-103 grid (launch only after the pilot passes): "
            "~26M-param byte-level decoder, batch 128, context 512, 15000 "
            "steps (~0.98B tokens), warmup 1000 + cosine, grad clip 1.0, "
            "wd 0.01 (Lion/Signum 0.1), beta2 0.95. AdamW, AlphaZero, Lion, "
            "Signum; two LRs per optimizer, two seeds. EF-style Fisher "
            "targets (incl. AlphaMixed, whose alpha=1/m target needs "
            "per-sample gradients every step) are probe-only at this scale."
        ),
        dataset="wikitext103",
        model="tiny_transformer",
        optimizers=[],
        learning_rates=[],
        seeds=[],
        batch_size=128,
        max_steps=15_000,
        context_length=512,
        n_layers=8,
        n_heads=8,
        d_model=512,
        beta2=0.95,
        weight_decay=0.01,
        probe_interval=1_500,
        fisher_subset_size=64,
        fisher_eval_batch_size=4,
        fisher_backend="auto",
        max_train_sequences=None,
        max_eval_sequences=None,
        max_eval_batches=None,
        lr_schedule="cosine",
        warmup_steps=1_000,
        grad_clip=1.0,
        random_sequence_loader=True,
        fixed_runs=[
            {"optimizer": optimizer, "learning_rate": lr, "seed": seed}
            for optimizer in ["AdamW", "EFAdamWAlphaZero"]
            for lr in [3e-4, 6e-4]
            for seed in [0, 1]
        ]
        + [
            {"optimizer": "LionW", "learning_rate": lr, "seed": seed, "beta2": 0.99, "weight_decay": 0.1}
            for lr in [3e-5, 6e-5]
            for seed in [0, 1]
        ]
        + [
            {"optimizer": "SignumW", "learning_rate": lr, "seed": seed, "weight_decay": 0.1}
            for lr in [3e-5, 6e-5]
            for seed in [0, 1]
        ],
    ),
}

SUITES["lm_wt103_midscale_pilot_confirm"] = replace(
    SUITES["lm_wt103_midscale_pilot"],
    name="lm_wt103_midscale_pilot_confirm",
    description=(
        "Two additional seeds for the 2000-step WikiText-103 pilot. This is "
        "the cheap stability gate before any 15000-step mid-scale grid."
    ),
    fixed_runs=[
        {"optimizer": optimizer, "learning_rate": 3e-4, "seed": seed}
        for optimizer in ["AdamW", "EFAdamWAlphaZero"]
        for seed in [1, 2]
    ],
)

SUITES["lm_wt103_midscale_gate"] = replace(
    SUITES["lm_wt103_midscale"],
    name="lm_wt103_midscale_gate",
    description=(
        "One-seed 15000-step WikiText-103 gate for AdamW and AlphaZero at the "
        "two planned learning rates. Select the long-run LR and verify stable "
        "behavior before launching confirmation seeds or the "
        "sign-optimizer comparison."
    ),
    fixed_runs=[
        {"optimizer": optimizer, "learning_rate": learning_rate, "seed": 0}
        for optimizer in ["AdamW", "EFAdamWAlphaZero"]
        for learning_rate in [3e-4, 6e-4]
    ],
)

SUITES["lm_wt103_endpoint_staged"] = replace(
    SUITES["lm_wt103_midscale"],
    name="lm_wt103_endpoint_staged",
    description=(
        "Ordered continuation after the four-cell WT-103 gate. First completes "
        "three-seed AdamW/alpha=0 evidence at validation-selected learning "
        "rates, then fills alternate and upper LR cells. Afterwards it runs the "
        "closest endpoint controls in decreasing relevance: Signum, AdaMomentum, "
        "Lion, and AdaBelief. Within each baseline, the most plausible LR completes "
        "for all three seeds before neighboring rates, so the queue is useful if "
        "stopped early. Per-sample-Fisher optimizers are intentionally excluded."
    ),
    fixed_runs=[
        # Minimal paper-usable confirmation first. Gate already contains seed 0.
        *[
            {"optimizer": "AdamW", "learning_rate": 6e-4, "seed": seed}
            for seed in [1, 2]
        ],
        *[
            {"optimizer": "EFAdamWAlphaZero", "learning_rate": 3e-4, "seed": seed}
            for seed in [1, 2]
        ],
        # Confirm alternate gate rates.
        *[
            {"optimizer": "EFAdamWAlphaZero", "learning_rate": 6e-4, "seed": seed}
            for seed in [1, 2]
        ],
        *[
            {"optimizer": "AdamW", "learning_rate": 3e-4, "seed": seed}
            for seed in [1, 2]
        ],
        # First direct endpoint and antecedent comparisons at their likely LRs.
        *[
            {"optimizer": "SignumW", "learning_rate": 1e-4, "seed": seed, "weight_decay": 0.1}
            for seed in [0, 1, 2]
        ],
        *[
            {
                "optimizer": "AdaMomentumW",
                "learning_rate": 1e-3,
                "seed": seed,
                "beta2": 0.999,
                "eps": 1e-16,
            }
            for seed in [0, 1, 2]
        ],
        # Boundary check and neighboring LR brackets follow the first comparison.
        *[
            {"optimizer": optimizer, "learning_rate": 1.2e-3, "seed": seed}
            for optimizer in ["AdamW", "EFAdamWAlphaZero"]
            for seed in [0, 1, 2]
        ],
        *[
            {"optimizer": "SignumW", "learning_rate": lr, "seed": seed, "weight_decay": 0.1}
            for lr in [3e-5, 3e-4]
            for seed in [0, 1, 2]
        ],
        *[
            {
                "optimizer": "AdaMomentumW",
                "learning_rate": lr,
                "seed": seed,
                "beta2": 0.999,
                "eps": 1e-16,
            }
            for lr in [3e-4, 3e-3]
            for seed in [0, 1, 2]
        ],
        # Nearby signed-momentum method.
        *[
            {
                "optimizer": "LionW",
                "learning_rate": lr,
                "seed": seed,
                "beta2": 0.99,
                "weight_decay": 0.1,
            }
            for lr in [6e-5, 3e-5, 1e-4]
            for seed in [0, 1, 2]
        ],
        # Complementary variance-residual intervention; least central here.
        *[
            {
                "optimizer": "AdaBeliefW",
                "learning_rate": lr,
                "seed": seed,
                "beta2": 0.999,
                "eps": 1e-16,
            }
            for lr in [1e-3, 3e-4, 3e-3]
            for seed in [0, 1, 2]
        ],
    ],
)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate sweep plans for language-model experiments.")
    parser.add_argument("--suite", choices=sorted(SUITES), default="lm_smoke")
    parser.add_argument("--output-dir", type=str, default="language_model_experiments/plans")
    parser.add_argument("--format", choices=["json", "shell", "both"], default="both")
    parser.add_argument(
        "--order",
        choices=["canonical", "corrected-first"],
        default="canonical",
        help=(
            "Command order only. Run IDs and output paths remain canonical so "
            "resumability is preserved."
        ),
    )
    return parser.parse_args()


def validate_suite(suite: SweepSuite):
    if suite.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if suite.fisher_eval_batch_size > suite.fisher_subset_size:
        raise ValueError("fisher_eval_batch_size cannot exceed fisher_subset_size")
    if suite.d_model % suite.n_heads != 0:
        raise ValueError("d_model must be divisible by n_heads")


def expand_suite(suite: SweepSuite):
    validate_suite(suite)
    commands = []
    if suite.fixed_runs is not None:
        for default_run_id, spec in enumerate(suite.fixed_runs):
            run_id = spec.get("run_id", default_run_id)
            if spec.get("fisher_alpha") is not None and spec["optimizer"] != "EFAdamWAlphaMixed":
                raise ValueError("fisher_alpha can only be used with EFAdamWAlphaMixed")
            result_dir = Path("language_model_experiments") / "results" / suite.name / suite.dataset / suite.model
            command = [
                "python",
                str(RUNNER.relative_to(PROJECT_ROOT)),
                "--dataset",
                suite.dataset,
                "--model",
                suite.model,
                "--optimizer_name",
                spec["optimizer"],
                "--learning_rate",
                str(spec["learning_rate"]),
                "--beta2",
                str(spec.get("beta2", suite.beta2)),
                "--weight_decay",
                str(spec.get("weight_decay", suite.weight_decay)),
                "--batch_size",
                str(spec.get("batch_size", suite.batch_size)),
                "--max_steps",
                str(suite.max_steps),
                "--context_length",
                str(suite.context_length),
                "--n_layers",
                str(suite.n_layers),
                "--n_heads",
                str(suite.n_heads),
                "--d_model",
                str(suite.d_model),
                "--probe_interval",
                str(suite.probe_interval),
                "--fisher_subset_size",
                str(suite.fisher_subset_size),
                "--fisher_probe_subsets",
                str(suite.fisher_probe_subsets),
                "--fisher_eval_batch_size",
                str(suite.fisher_eval_batch_size),
                "--fisher_backend",
                suite.fisher_backend,
                "--seed",
                str(spec["seed"]),
                "--run_id",
                str(run_id),
                "--output_dir",
                str(result_dir),
            ]
            if suite.max_train_sequences is not None:
                command.extend(["--max_train_sequences", str(suite.max_train_sequences)])
            if suite.max_eval_sequences is not None:
                command.extend(["--max_eval_sequences", str(suite.max_eval_sequences)])
            if suite.max_eval_batches is not None:
                command.extend(["--max_eval_batches", str(suite.max_eval_batches)])
            if spec.get("fisher_alpha") is not None:
                command.extend(["--fisher_alpha", str(spec["fisher_alpha"])])
            if spec.get("eps") is not None:
                command.extend(["--eps", str(spec["eps"])])
            command.extend(_schedule_args(suite))
            commands.append(command)
        return commands
    for run_id, (optimizer, lr, seed, fisher_alpha) in enumerate(
        product(suite.optimizers, suite.learning_rates, suite.seeds, suite.fisher_alphas)
    ):
        if fisher_alpha is not None and optimizer != "EFAdamWAlphaMixed":
            raise ValueError("fisher_alphas can only be used with EFAdamWAlphaMixed")
        result_dir = Path("language_model_experiments") / "results" / suite.name / suite.dataset / suite.model
        command = [
            "python",
            str(RUNNER.relative_to(PROJECT_ROOT)),
            "--dataset",
            suite.dataset,
            "--model",
            suite.model,
            "--optimizer_name",
            optimizer,
            "--learning_rate",
            str(lr),
            "--beta2",
            str(suite.beta2),
            "--weight_decay",
            str(suite.weight_decay),
            "--batch_size",
            str(suite.batch_size),
            "--max_steps",
            str(suite.max_steps),
            "--context_length",
            str(suite.context_length),
            "--n_layers",
            str(suite.n_layers),
            "--n_heads",
            str(suite.n_heads),
            "--d_model",
            str(suite.d_model),
            "--probe_interval",
            str(suite.probe_interval),
            "--fisher_subset_size",
            str(suite.fisher_subset_size),
            "--fisher_probe_subsets",
            str(suite.fisher_probe_subsets),
            "--fisher_eval_batch_size",
            str(suite.fisher_eval_batch_size),
            "--fisher_backend",
            suite.fisher_backend,
            "--seed",
            str(seed),
            "--run_id",
            str(run_id),
            "--output_dir",
            str(result_dir),
        ]
        if suite.max_train_sequences is not None:
            command.extend(["--max_train_sequences", str(suite.max_train_sequences)])
        if suite.max_eval_sequences is not None:
            command.extend(["--max_eval_sequences", str(suite.max_eval_sequences)])
        if suite.max_eval_batches is not None:
            command.extend(["--max_eval_batches", str(suite.max_eval_batches)])
        if fisher_alpha is not None:
            command.extend(["--fisher_alpha", str(fisher_alpha)])
        command.extend(_schedule_args(suite))
        commands.append(command)
    return commands


def _schedule_args(suite: SweepSuite) -> list[str]:
    args = []
    if suite.lr_schedule != "constant":
        args += ["--lr_schedule", suite.lr_schedule, "--warmup_steps", str(suite.warmup_steps)]
    if suite.grad_clip > 0:
        args += ["--grad_clip", str(suite.grad_clip)]
    if suite.random_sequence_loader:
        args.append("--random_sequence_loader")
    return args


def order_commands(commands, order: str):
    if order == "canonical":
        return list(commands)
    if order != "corrected-first":
        raise ValueError(f"Unknown order: {order}")

    def key(item):
        command_index, command = item
        optimizer = command[command.index("--optimizer_name") + 1]
        learning_rate = float(command[command.index("--learning_rate") + 1])
        is_corrected = optimizer in CORRECTED_VARIANTS
        is_lr3e4 = abs(learning_rate - 3e-4) < 1e-12
        return (not (is_corrected and is_lr3e4), command_index)

    return [command for _, command in sorted(enumerate(commands), key=key)]


def render_shell(commands):
    return "\n".join(shlex.join(command) for command in commands) + "\n"


def write_outputs(suite: SweepSuite, commands, output_dir: Path, output_format: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite": asdict(suite),
        "n_commands": len(commands),
        "commands": commands,
    }
    json_path = output_dir / f"{suite.name}.json"
    shell_path = output_dir / f"{suite.name}.sh"
    if output_format in {"json", "both"}:
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if output_format in {"shell", "both"}:
        shell_path.write_text(render_shell(commands), encoding="utf-8")
    return json_path, shell_path


def main():
    args = parse_args()
    suite = SUITES[args.suite]
    commands = order_commands(expand_suite(suite), args.order)
    json_path, shell_path = write_outputs(suite, commands, Path(args.output_dir), args.format)
    print(f"Suite:       {suite.name}")
    print(f"Description: {suite.description}")
    print(f"Order:       {args.order}")
    print(f"Commands:    {len(commands)}")
    if args.format in {"json", "both"}:
        print(f"JSON:        {json_path}")
    if args.format in {"shell", "both"}:
        print(f"Shell:       {shell_path}")


if __name__ == "__main__":
    main()
