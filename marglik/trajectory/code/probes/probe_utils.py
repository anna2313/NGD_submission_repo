"""Shared helpers that must hold for every optimizer split: clear all model gradients, not one optimizer's.

Added in the repair (review finding 1): with Shampoo/Muon on the block matrices and Adam on the rest, clearing through
one optimizer left the other's gradients accumulating across training steps and across Fisher-probe examples.
"""

from collections.abc import Callable, Iterable

import torch


def train_step(model: torch.nn.Module, loss_fn: Callable[[], torch.Tensor], steppers: Iterable[Callable[[], None]]) -> float:
    """One step: clear every parameter gradient of `model`, backpropagate `loss_fn()`, call each stepper once."""
    model.zero_grad(set_to_none=True)
    loss = loss_fn()
    loss.backward()
    for step in steppers:
        step()
    return float(loss.detach())


def per_example_sq_grads(model: torch.nn.Module, params: list[torch.nn.Parameter], losses: Iterable[Callable[[], torch.Tensor]]) -> torch.Tensor:
    """Mean over examples of the squared per-example gradient (diagonal empirical Fisher), flattened over `params`.

    Every model gradient is cleared before each example and after the last, so nothing leaks into training.
    Parameters without a gradient for an example contribute zeros.
    """
    total = torch.zeros(sum(p.numel() for p in params), device=params[0].device, dtype=torch.float32)
    n = 0
    for loss_fn in losses:
        model.zero_grad(set_to_none=True)
        loss_fn().backward()
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in params])
        total += g * g
        n += 1
    model.zero_grad(set_to_none=True)
    return total / max(n, 1)
