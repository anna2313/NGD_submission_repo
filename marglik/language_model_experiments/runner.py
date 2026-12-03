import argparse
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, grad, vmap
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Keep the repo root ahead of this script's own directory so that
# `import optimizers` resolves to the shared top-level module instead of
# language_model_experiments/optimizers.py when the runner is executed as a
# script (the script dir is sys.path[0]).
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from language_model_experiments.data import lm_dataset_checksums, load_lm_datasets  # noqa: E402
from language_model_experiments.models import build_model, perplexity, sequence_cross_entropy  # noqa: E402
from language_model_experiments.optimizers import (  # noqa: E402
    EFAdamW,
    EFAdamWAlphaMixed,
    EFAdamWAlphaZero,
    EFAdamWBatchScaled,
    EFAdamWNormMatched,
    ReAdamW,
    flat_exp_avg_sq,
)
from asdl_fisher import diag_empirical_fisher_asdl, flat_gradient_sum, flatten_tensors  # noqa: E402
from optimizers import AdaBelief, AdaMomentum, Lion, Signum  # noqa: E402
from ngd_tools.provenance import collect_runtime_provenance  # noqa: E402


OPTIMIZERS = {
    "AdamW",
    "ReAdamW",
    "EFAdamW",
    "EFAdamWBatchScaled",
    "EFAdamWNormMatched",
    "EFAdamWAlphaMixed",
    "EFAdamWAlphaZero",
    "LionW",
    "SignumW",
    "AdaBeliefW",
    "AdaMomentumW",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run one language-model Adam/Fisher diagnostic experiment.")
    parser.add_argument("--dataset", choices=["wikitext2", "wikitext103", "toy_text"], required=True)
    parser.add_argument("--model", choices=["tiny_transformer"], default="tiny_transformer")
    parser.add_argument("--optimizer_name", choices=sorted(OPTIMIZERS), default="ReAdamW")
    parser.add_argument("--max_steps", type=int, default=10_000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--context_length", type=int, default=128)
    parser.add_argument("--learning_rate", "--lr", type=float, default=3e-4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument(
        "--lr_schedule",
        choices=["constant", "cosine"],
        default="constant",
        help="cosine uses linear warmup for --warmup_steps then cosine decay to --min_lr_ratio * lr.",
    )
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument(
        "--grad_clip",
        type=float,
        default=0.0,
        help="Global gradient-norm clip threshold; 0 disables clipping. Keep identical across compared optimizers.",
    )
    parser.add_argument(
        "--fisher_alpha",
        type=float,
        default=None,
        help="Override the Fisher weight for EFAdamWAlphaMixed. Defaults to 1 / batch_size.",
    )
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--probe_interval", type=int, default=500)
    parser.add_argument("--fisher_subset_size", type=int, default=128)
    parser.add_argument(
        "--fisher_probe_subsets",
        type=int,
        default=3,
        help="Number of independent probe subsets for probe-eFIM uncertainty.",
    )
    parser.add_argument("--fisher_eval_batch_size", type=int, default=16)
    parser.add_argument("--fisher_backend", choices=["auto", "asdl", "vmap"], default="auto")
    parser.add_argument("--max_train_sequences", type=int, default=None)
    parser.add_argument("--max_eval_sequences", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    parser.add_argument(
        "--evaluate_test",
        action="store_true",
        help=(
            "Evaluate the official test split after training. LR-grid plans omit "
            "this flag; enable it only for validation-selected configurations."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run_id", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="language_model_experiments/results")
    parser.add_argument("--name_of_json_output_file", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--device_sequence_loader",
        action="store_true",
        help="Keep token arrays on device and sample LM batches there, avoiding DataLoader CPU transfer overhead.",
    )
    parser.add_argument(
        "--random_sequence_loader",
        action="store_true",
        help=(
            "Sample random window starts with replacement while keeping tokens on CPU. "
            "This avoids constructing a full permutation for very large window populations."
        ),
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help="Allow TF32 matmul/cuDNN during training. ASDL Fisher code keeps its own precision safeguards.",
    )
    return parser.parse_args()


def validate_args(args):
    if args.max_steps <= 0:
        raise ValueError("--max_steps must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive")
    if args.context_length <= 0:
        raise ValueError("--context_length must be positive")
    if args.probe_interval <= 0:
        raise ValueError("--probe_interval must be positive")
    if args.fisher_subset_size <= 0:
        raise ValueError("--fisher_subset_size must be positive")
    if args.fisher_probe_subsets <= 0:
        raise ValueError("--fisher_probe_subsets must be positive")
    if args.fisher_eval_batch_size <= 0:
        raise ValueError("--fisher_eval_batch_size must be positive")
    if args.fisher_eval_batch_size > args.fisher_subset_size:
        raise ValueError("--fisher_eval_batch_size cannot exceed --fisher_subset_size")
    if args.d_model % args.n_heads != 0:
        raise ValueError("--d_model must be divisible by --n_heads")
    if args.device_sequence_loader and args.random_sequence_loader:
        raise ValueError("choose at most one random sequence loader")
    if args.fisher_alpha is not None:
        if args.optimizer_name != "EFAdamWAlphaMixed":
            raise ValueError("--fisher_alpha is only supported with EFAdamWAlphaMixed")
        if not 0.0 <= args.fisher_alpha <= 1.0:
            raise ValueError("--fisher_alpha must be in [0, 1]")


def resolve_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return device


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(args, model):
    kwargs = dict(
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )
    if args.optimizer_name == "AdamW":
        return torch.optim.AdamW(model.parameters(), **kwargs)
    local_kwargs = {**kwargs, "batch_size": args.batch_size}
    if args.optimizer_name == "ReAdamW":
        return ReAdamW(model.parameters(), **local_kwargs)
    if args.optimizer_name == "EFAdamW":
        return EFAdamW(model.parameters(), **local_kwargs)
    if args.optimizer_name == "EFAdamWBatchScaled":
        return EFAdamWBatchScaled(model.parameters(), **local_kwargs)
    if args.optimizer_name == "EFAdamWNormMatched":
        return EFAdamWNormMatched(model.parameters(), **local_kwargs)
    if args.optimizer_name == "EFAdamWAlphaMixed":
        return EFAdamWAlphaMixed(model.parameters(), fisher_alpha=args.fisher_alpha, **local_kwargs)
    if args.optimizer_name == "EFAdamWAlphaZero":
        return EFAdamWAlphaZero(model.parameters(), **local_kwargs)
    if args.optimizer_name == "LionW":
        return Lion(
            model.parameters(),
            lr=args.learning_rate,
            betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay,
        )
    if args.optimizer_name == "SignumW":
        return Signum(
            model.parameters(),
            lr=args.learning_rate,
            momentum=args.beta1,
            weight_decay=args.weight_decay,
        )
    if args.optimizer_name == "AdaBeliefW":
        return AdaBelief(model.parameters(), decoupled_weight_decay=True, **kwargs)
    if args.optimizer_name == "AdaMomentumW":
        return AdaMomentum(model.parameters(), decoupled_weight_decay=True, **kwargs)
    raise ValueError(f"Unknown optimizer: {args.optimizer_name}")


class DeviceRandomSequenceLoader:
    """Sample language-model batches directly from a token tensor on device."""

    def __init__(self, dataset, batch_size, context_length, device, seed):
        self.tokens = dataset.tokens.to(device, non_blocking=True)
        self.n_sequences = int(dataset.n_sequences)
        self.stride = int(getattr(dataset, "stride", 1))
        self.batch_size = batch_size
        self.context_length = context_length
        self.device = device
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(seed)

    def __iter__(self):
        for _ in range(len(self)):
            starts = torch.randint(
                self.n_sequences,
                (self.batch_size,),
                generator=self.generator,
                device=self.device,
            )
            yield sequence_batch_from_starts(self.tokens, starts * self.stride, self.context_length)

    def __len__(self):
        return max(1, math.ceil(self.n_sequences / self.batch_size))


class RandomSequenceLoader:
    """Random-start loader that scales without a permutation of all windows."""

    def __init__(self, dataset, batch_size, context_length, seed):
        self.tokens = dataset.tokens
        self.n_sequences = int(dataset.n_sequences)
        self.stride = int(getattr(dataset, "stride", 1))
        self.batch_size = batch_size
        self.context_length = context_length
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        for _ in range(len(self)):
            starts = torch.randint(
                self.n_sequences,
                (self.batch_size,),
                generator=self.generator,
            )
            yield sequence_batch_from_starts(
                self.tokens, starts * self.stride, self.context_length
            )

    def __len__(self):
        return max(1, math.ceil(self.n_sequences / self.batch_size))


class DeviceSequentialSequenceLoader:
    def __init__(self, dataset, batch_size, context_length, device, max_batches=None):
        self.tokens = dataset.tokens.to(device, non_blocking=True)
        self.n_sequences = int(dataset.n_sequences)
        self.stride = int(getattr(dataset, "stride", 1))
        self.batch_size = batch_size
        self.context_length = context_length
        self.device = device
        self.max_batches = max_batches

    def __iter__(self):
        n_batches = len(self)
        for batch_idx in range(n_batches):
            start = batch_idx * self.batch_size
            end = min(start + self.batch_size, self.n_sequences)
            starts = torch.arange(start, end, device=self.device) * self.stride
            yield sequence_batch_from_starts(self.tokens, starts, self.context_length)

    def __len__(self):
        n_batches = max(1, math.ceil(self.n_sequences / self.batch_size))
        return min(n_batches, self.max_batches) if self.max_batches is not None else n_batches


class DeviceFixedSequenceLoader:
    def __init__(self, dataset, starts, batch_size, context_length, device):
        self.tokens = dataset.tokens.to(device, non_blocking=True)
        self.starts = starts.to(device=device, dtype=torch.long)
        self.batch_size = batch_size
        self.context_length = context_length

    def __iter__(self):
        for start in range(0, len(self.starts), self.batch_size):
            starts = self.starts[start:start + self.batch_size]
            yield sequence_batch_from_starts(self.tokens, starts, self.context_length)

    def __len__(self):
        return max(1, math.ceil(len(self.starts) / self.batch_size))


def sequence_batch_from_starts(tokens, starts, context_length):
    offsets = torch.arange(context_length + 1, device=tokens.device)
    chunks = tokens[starts[:, None] + offsets[None, :]]
    return chunks[:, :-1], chunks[:, 1:]


class CrossEntropyModelView(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        return self.model(inputs).transpose(1, 2)


def output_path(args) -> Path:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.name_of_json_output_file:
        return output_dir / args.name_of_json_output_file
    return output_dir / f"{args.optimizer_name}_{args.beta2}_{args.batch_size}_{args.run_id}.json"


def run(args) -> dict:
    validate_args(args)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    train_dataset, val_dataset, test_dataset, tokenizer = load_lm_datasets(
        args.dataset,
        args.data_dir,
        args.context_length,
        max_train_sequences=args.max_train_sequences,
        max_eval_sequences=args.max_eval_sequences,
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    train_gen = torch.Generator().manual_seed(args.seed)
    if args.device_sequence_loader:
        train_loader = DeviceRandomSequenceLoader(
            train_dataset, args.batch_size, args.context_length, device, args.seed
        )
        val_loader = DeviceSequentialSequenceLoader(
            val_dataset, args.batch_size, args.context_length, device, args.max_eval_batches
        )
        test_loader = DeviceSequentialSequenceLoader(
            test_dataset, args.batch_size, args.context_length, device, args.max_eval_batches
        )
        probe_loaders = build_probe_loaders(train_dataset, args, device=device)
    elif args.random_sequence_loader:
        train_loader = RandomSequenceLoader(
            train_dataset, args.batch_size, args.context_length, args.seed
        )
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
        probe_loaders = build_probe_loaders(train_dataset, args)
    else:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, generator=train_gen)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
        probe_loaders = build_probe_loaders(train_dataset, args)
    model = build_model(
        args.model,
        vocab_size=tokenizer.vocab_size,
        context_length=args.context_length,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_model=args.d_model,
        dropout=args.dropout,
    ).to(device)
    optimizer = build_optimizer(args, model)

    start_time = time.time()
    probe_metrics = []
    last_train_loss = float("nan")
    train_iter = iter(train_loader)

    def clip_gradients():
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

    for step in range(1, args.max_steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        model.train()
        lr_step = learning_rate_at_step(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr_step
        inputs, targets = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = sequence_cross_entropy(logits, targets)
        loss.backward()
        last_train_loss = float(loss.detach().cpu())

        if args.optimizer_name.startswith("EFAdamW"):
            if not optimizer.needs_fisher:
                # alpha_zero-style targets only need the batch gradient already
                # in p.grad, so skip the expensive per-sample Fisher pass.
                clip_gradients()
                optimizer.step_with_diag_empirical_fisher(None)
            elif args.fisher_backend in {"auto", "asdl"}:
                diag_empirical_fisher = diag_empirical_fisher_asdl(
                    CrossEntropyModelView(model),
                    torch.nn.CrossEntropyLoss(),
                    inputs,
                    targets,
                )
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs)
                loss = sequence_cross_entropy(logits, targets)
                loss.backward()
                clip_gradients()
                optimizer.step_with_diag_empirical_fisher(diag_empirical_fisher)
            else:
                clip_gradients()
                per_sample_grads = per_sample_gradients(model, inputs, targets)
                optimizer.step(per_sample_grads)
        else:
            clip_gradients()
            optimizer.step()

        if step % args.probe_interval == 0 or step == args.max_steps:
            probe_metric = evaluate_probe(model, optimizer, probe_loaders, val_loader, args, device, step, last_train_loss)
            probe_metrics.append(probe_metric)
            print(
                json.dumps(
                    {
                        "step": step,
                        "train_loss": probe_metric["train_loss"],
                        "validation_perplexity": probe_metric["validation_perplexity"],
                        "runtime_seconds": time.time() - start_time,
                    }
                ),
                flush=True,
            )

    validation_loss = evaluate_loss(model, val_loader, device, args.max_eval_batches)
    test_loss = None
    if args.evaluate_test:
        test_loss = evaluate_loss(model, test_loader, device, args.max_eval_batches)
    summary = {
        "train_loss": last_train_loss,
        "validation_loss": validation_loss,
        "validation_perplexity": perplexity(validation_loss),
        "test_loss": test_loss,
        "test_perplexity": perplexity(test_loss) if test_loss is not None else None,
        "runtime_seconds": time.time() - start_time,
    }
    if probe_metrics:
        summary.update({key: value for key, value in probe_metrics[-1].items() if key != "step"})
    data_stats = {
        "train_tokens": int(train_dataset.tokens.numel()),
        "train_window_population": int(train_dataset.n_sequences),
        "train_token_occurrences_processed": int(args.max_steps) * int(args.batch_size) * int(args.context_length),
        "train_sampling": (
            "iid_window_starts_with_replacement"
            if args.random_sequence_loader or args.device_sequence_loader
            else "epoch_shuffle_without_replacement"
        ),
        "val_tokens": int(val_dataset.tokens.numel()),
        "val_eval_sequences": int(val_dataset.n_sequences),
        "val_eval_stride": int(val_dataset.stride),
        "test_tokens": int(test_dataset.tokens.numel()),
        "test_eval_sequences": int(test_dataset.n_sequences),
        "test_eval_stride": int(test_dataset.stride),
        "dataset_sha256": lm_dataset_checksums(args.dataset, args.data_dir),
    }
    return {
        "config": vars(args),
        "summary": _jsonify(summary),
        "data_stats": data_stats,
        "probe_metrics": _jsonify(probe_metrics),
        "status": "ok",
    }


def learning_rate_at_step(step: int, args) -> float:
    peak = args.learning_rate
    if args.lr_schedule == "constant":
        return peak
    if args.warmup_steps > 0 and step <= args.warmup_steps:
        return peak * step / args.warmup_steps
    span = max(1, args.max_steps - args.warmup_steps)
    progress = min(1.0, (step - args.warmup_steps) / span)
    min_lr = peak * args.min_lr_ratio
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_probe_loaders(train_dataset, args, device=None):
    """Independent probe subsets so probe-eFIM uncertainty can be reported."""
    size = min(args.fisher_subset_size, len(train_dataset))
    stride = int(getattr(train_dataset, "stride", 1))
    loaders = []
    for subset_index in range(args.fisher_probe_subsets):
        gen = torch.Generator().manual_seed(args.seed + 9973 * subset_index)
        indices = torch.randperm(len(train_dataset), generator=gen)[:size]
        if device is not None:
            loaders.append(
                DeviceFixedSequenceLoader(
                    train_dataset,
                    indices * stride,
                    args.fisher_eval_batch_size,
                    args.context_length,
                    device,
                )
            )
        else:
            subset = Subset(train_dataset, indices.tolist())
            loaders.append(DataLoader(subset, batch_size=args.fisher_eval_batch_size, shuffle=False))
    return loaders


def move_batch(batch, device):
    inputs, targets = batch
    return inputs.to(device), targets.to(device)


def evaluate_loss(model, loader, device, max_batches: int | None):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            inputs, targets = move_batch(batch, device)
            logits = model(inputs)
            loss_sum = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="sum",
            )
            total_loss += float(loss_sum.detach().cpu())
            total_tokens += targets.numel()
    return total_loss / max(total_tokens, 1)


def evaluate_probe(model, optimizer, probe_loaders, val_loader, args, device, step: int, train_loss: float) -> dict:
    model.eval()
    subset_stats = []
    for probe_loader in probe_loaders:
        if args.fisher_backend in {"auto", "asdl"}:
            subset_stats.append(probe_gradient_stats_asdl(model, probe_loader, device))
        else:
            subset_stats.append(probe_gradient_stats(model, probe_loader, device))
    second_moment = flat_exp_avg_sq(optimizer).detach().to(device)
    denominator = second_moment.clamp_min(0).sqrt().add(args.eps)

    per_subset = []
    for empirical_fisher, mean_grad, n_examples in subset_stats:
        predicted_target = predicted_batch_target(empirical_fisher, mean_grad, n_examples, args.batch_size)
        efim_denominator = empirical_fisher.clamp_min(0).sqrt().add(args.eps)
        predicted_denominator = predicted_target.clamp_min(0).sqrt().add(args.eps)
        per_subset.append({
            "empirical_fisher_diag_norm": vector_norm(empirical_fisher),
            "predicted_batch_target_norm": vector_norm(predicted_target),
            "denominator_to_efim_ratio": ratio(vector_norm(denominator), vector_norm(efim_denominator)),
            "denominator_to_predicted_batch_ratio": ratio(vector_norm(denominator), vector_norm(predicted_denominator)),
            "relative_error_to_efim_target": relative_error(second_moment, empirical_fisher),
            "relative_error_to_predicted_batch_target": relative_error(second_moment, predicted_target),
            "cosine_to_efim_target": cosine(second_moment, empirical_fisher),
            "cosine_to_predicted_batch_target": cosine(second_moment, predicted_target),
        })

    validation_loss = evaluate_loss(model, val_loader, device, args.max_eval_batches)
    metrics = {
        "step": step,
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "validation_perplexity": perplexity(validation_loss),
        "second_moment_norm": vector_norm(second_moment),
        "denominator_norm": vector_norm(denominator),
        "probe_n_subsets": len(per_subset),
    }
    # Report the probe-derived metrics as means across independent subsets, with
    # across-subset std quantifying probe-eFIM estimation uncertainty.
    for key in per_subset[0]:
        values = [stats[key] for stats in per_subset]
        metrics[key] = float(sum(values) / len(values))
        if len(values) > 1:
            mean_value = metrics[key]
            metrics[f"{key}_probe_std"] = float(
                (sum((v - mean_value) ** 2 for v in values) / (len(values) - 1)) ** 0.5
            )
    if len(subset_stats) > 1:
        fishers = [stats[0] for stats in subset_stats]
        pair_cosines = []
        pair_relative_l2 = []
        for i in range(len(fishers)):
            for j in range(i + 1, len(fishers)):
                pair_cosines.append(cosine(fishers[i], fishers[j]))
                pair_relative_l2.append(
                    vector_norm(fishers[i] - fishers[j])
                    / max(vector_norm((fishers[i] + fishers[j]) / 2), 1e-12)
                )
        metrics["probe_efim_pairwise_cosine"] = float(sum(pair_cosines) / len(pair_cosines))
        metrics["probe_efim_pairwise_relative_l2"] = float(sum(pair_relative_l2) / len(pair_relative_l2))
    return metrics


def probe_gradient_stats(model, probe_loader, device) -> tuple[torch.Tensor, torch.Tensor, int]:
    sum_grads = None
    sum_sq_grads = None
    n_examples = 0
    for batch in probe_loader:
        inputs, targets = move_batch(batch, device)
        grads = per_sample_gradients(model, inputs, targets)
        flat = torch.cat([g.reshape(g.size(0), -1) for g in grads], dim=1).detach()
        batch_sum = flat.sum(dim=0)
        batch_sum_sq = flat.pow(2).sum(dim=0)
        sum_grads = batch_sum if sum_grads is None else sum_grads + batch_sum
        sum_sq_grads = batch_sum_sq if sum_sq_grads is None else sum_sq_grads + batch_sum_sq
        n_examples += flat.size(0)
    if n_examples == 0:
        raise ValueError("probe subset is empty")
    return sum_sq_grads / n_examples, sum_grads / n_examples, n_examples


def probe_gradient_stats_asdl(model, probe_loader, device) -> tuple[torch.Tensor, torch.Tensor, int]:
    ce_model = CrossEntropyModelView(model)
    loss_fn = torch.nn.CrossEntropyLoss()
    sum_diag = None
    sum_grads = None
    n_examples = 0
    for batch in probe_loader:
        inputs, targets = move_batch(batch, device)
        diag = flatten_tensors(diag_empirical_fisher_asdl(ce_model, loss_fn, inputs, targets))
        grad_sum = flat_gradient_sum(ce_model, loss_fn, inputs, targets)
        batch_size = inputs.size(0)
        sum_diag = diag * batch_size if sum_diag is None else sum_diag + diag * batch_size
        sum_grads = grad_sum if sum_grads is None else sum_grads + grad_sum
        n_examples += batch_size
    if n_examples == 0:
        raise ValueError("probe subset is empty")
    return sum_diag / n_examples, sum_grads / n_examples, n_examples


def per_sample_gradients(model, inputs, targets):
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

    def loss_for_sample(params, buffers, sample, target):
        logits = functional_call(model, (params, buffers), (sample.unsqueeze(0),))
        return sequence_cross_entropy(logits, target.unsqueeze(0))

    grad_dict = vmap(
        grad(loss_for_sample),
        in_dims=(None, None, 0, 0),
        randomness="same",
    )(params, buffers, inputs, targets)
    return [grad_dict[name] for name in params]


def predicted_batch_target(empirical_fisher, mean_grad, n_examples: int, batch_size: int):
    if n_examples <= 1 or batch_size <= 1:
        return empirical_fisher
    cross_term = (n_examples * mean_grad.pow(2) - empirical_fisher) / (n_examples - 1)
    alpha = 1.0 / float(batch_size)
    return alpha * empirical_fisher + (1.0 - alpha) * cross_term


def vector_norm(vector: torch.Tensor) -> float:
    return float(vector.detach().norm().cpu())


def ratio(numerator: float, denominator: float) -> float:
    return numerator / max(denominator, 1e-12)


def relative_error(value: torch.Tensor, target: torch.Tensor) -> float:
    return vector_norm(value - target) / max(vector_norm(target), 1e-12)


def cosine(value: torch.Tensor, target: torch.Tensor) -> float:
    denom = value.norm() * target.norm()
    if denom.item() <= 0:
        return float("nan")
    return float(torch.dot(value, target).div(denom).detach().cpu())


def _jsonify(value):
    if isinstance(value, dict):
        return {key: _jsonify(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonify(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonify(item) for item in value]
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return str(value)
    if isinstance(value, torch.Tensor):
        return _jsonify(value.detach().cpu().tolist())
    return value


def main():
    args = parse_args()
    out = output_path(args)
    try:
        payload = run(args)
    except Exception as exc:  # noqa: BLE001
        payload = {
            "config": vars(args),
            "summary": {},
            "probe_metrics": [],
            "status": "error",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(limit=8),
        }
        payload["command"] = [
            "python",
            "language_model_experiments/runner.py",
            *sys.argv[1:],
        ]
        payload["provenance"] = collect_runtime_provenance(PROJECT_ROOT)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        raise
    payload["command"] = [
        "python",
        "language_model_experiments/runner.py",
        *sys.argv[1:],
    ]
    payload["provenance"] = collect_runtime_provenance(PROJECT_ROOT)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
