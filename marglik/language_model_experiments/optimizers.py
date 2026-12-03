import torch
from torch.optim import Optimizer


class ReAdamW(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        batch_size: int | None = None,
    ):
        if lr < 0:
            raise ValueError("lr must be non-negative")
        if eps < 0:
            raise ValueError("eps must be non-negative")
        if not 0 <= betas[0] < 1 or not 0 <= betas[1] < 1:
            raise ValueError("betas must be in [0, 1)")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.batch_size = batch_size

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        return self._step_with_targets(None, closure_loss=loss)

    @torch.no_grad()
    def _step_with_targets(self, second_moment_targets, closure_loss=None):
        target_index = 0
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("ReAdamW does not support sparse gradients")
                if group["weight_decay"] != 0:
                    p.mul_(1 - group["lr"] * group["weight_decay"])

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                bias_correction1 = 1 - beta1 ** state["step"]
                bias_correction2 = 1 - beta2 ** state["step"]

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                target = grad.pow(2) if second_moment_targets is None else second_moment_targets[target_index]
                if target.shape != p.shape:
                    raise ValueError(
                        "second-moment target does not match parameter shape: "
                        f"{tuple(target.shape)} vs {tuple(p.shape)}"
                    )
                exp_avg_sq.mul_(beta2).add_(target, alpha=1 - beta2)

                denom = exp_avg_sq.sqrt().div_(bias_correction2**0.5).add_(group["eps"])
                p.addcdiv_(exp_avg, denom, value=-(group["lr"] / bias_correction1))
                target_index += 1
        return closure_loss


class EFAdamW(ReAdamW):
    def __init__(
        self,
        *args,
        fisher_scale: str = "none",
        norm_match_beta: float = 0.9,
        fisher_alpha: float | None = None,
        **kwargs,
    ):
        if fisher_scale not in {"none", "batch", "norm_match", "alpha_mixed", "alpha_zero"}:
            raise ValueError("invalid fisher_scale")
        if fisher_alpha is not None and not 0.0 <= fisher_alpha <= 1.0:
            raise ValueError("fisher_alpha must be in [0, 1]")
        super().__init__(*args, **kwargs)
        self.fisher_scale = fisher_scale
        self.norm_match_beta = norm_match_beta
        self.fisher_alpha = fisher_alpha
        self._norm_match_v_scale = None

    @property
    def needs_fisher(self) -> bool:
        """Whether steps require per-sample Fisher input.

        alpha_zero (and alpha_mixed with fisher_alpha=0) only uses the squared
        bias-corrected first moment, so per-sample gradients can be skipped.
        """
        if self.fisher_scale == "alpha_zero":
            return False
        if self.fisher_scale == "alpha_mixed" and self.fisher_alpha == 0.0:
            return False
        return True

    @torch.no_grad()
    def step(self, per_sample_grads, closure=None):
        diag_empirical_fisher = [grads.pow(2).mean(dim=0) for grads in per_sample_grads]
        return self.step_with_diag_empirical_fisher(diag_empirical_fisher, closure=closure)

    @torch.no_grad()
    def step_with_diag_empirical_fisher(self, diag_empirical_fisher, closure=None):
        targets = self._make_targets(diag_empirical_fisher)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        return self._step_with_targets(targets, closure_loss=loss)

    def _make_targets(self, diag_empirical_fisher):
        if diag_empirical_fisher is None and self.needs_fisher:
            raise ValueError(
                f"fisher_scale={self.fisher_scale!r} requires diag_empirical_fisher"
            )
        if self.fisher_scale == "batch":
            scale = 1.0 / float(self.batch_size)
            return [target * scale for target in diag_empirical_fisher]
        if self.fisher_scale == "norm_match":
            scale = self._current_norm_match_scale(diag_empirical_fisher)
            return [target * scale for target in diag_empirical_fisher]
        if self.fisher_scale in {"alpha_mixed", "alpha_zero"}:
            return self._alpha_targets(diag_empirical_fisher)
        return diag_empirical_fisher

    def _current_norm_match_scale(self, diag_empirical_fisher) -> float:
        grad_norm_sq = None
        ef_norm_sq = None
        target_index = 0
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g_sq = p.grad.detach().pow(2).sum()
                ef_sq = diag_empirical_fisher[target_index].detach().clamp_min(0).sum()
                grad_norm_sq = g_sq if grad_norm_sq is None else grad_norm_sq + g_sq
                ef_norm_sq = ef_sq if ef_norm_sq is None else ef_norm_sq + ef_sq
                target_index += 1
        if ef_norm_sq is None or ef_norm_sq.item() <= 0:
            return 1.0
        current = (grad_norm_sq / ef_norm_sq).item()
        if self._norm_match_v_scale is None:
            self._norm_match_v_scale = current
        else:
            self._norm_match_v_scale = (
                self.norm_match_beta * self._norm_match_v_scale
                + (1 - self.norm_match_beta) * current
            )
        return self._norm_match_v_scale

    def _alpha_targets(self, diag_empirical_fisher):
        targets = []
        target_index = 0
        if self.fisher_scale == "alpha_zero":
            alpha = 0.0
        else:
            alpha = self.fisher_alpha if self.fisher_alpha is not None else 1.0 / float(self.batch_size)
        for group in self.param_groups:
            beta1 = group["betas"][0]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    m_hat = p.grad.detach()
                else:
                    step = state["step"] + 1
                    next_exp_avg = state["exp_avg"] * beta1 + p.grad.detach() * (1 - beta1)
                    m_hat = next_exp_avg / (1 - beta1**step)
                if alpha == 0.0:
                    targets.append(m_hat.pow(2))
                else:
                    targets.append(alpha * diag_empirical_fisher[target_index] + (1 - alpha) * m_hat.pow(2))
                target_index += 1
        return targets


class EFAdamWBatchScaled(EFAdamW):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("fisher_scale", "batch")
        super().__init__(*args, **kwargs)


class EFAdamWNormMatched(EFAdamW):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("fisher_scale", "norm_match")
        super().__init__(*args, **kwargs)


class EFAdamWAlphaMixed(EFAdamW):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("fisher_scale", "alpha_mixed")
        super().__init__(*args, **kwargs)


class EFAdamWAlphaZero(EFAdamW):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("fisher_scale", "alpha_zero")
        super().__init__(*args, **kwargs)


def flat_exp_avg_sq(optimizer: Optimizer) -> torch.Tensor:
    values = []
    for group in optimizer.param_groups:
        # Sign-based optimizers (e.g. Signum) have no betas and no second
        # moment; their parameters fall through to the zeros branch below.
        beta2 = group.get("betas", (0.0, 0.0))[1]
        for p in group["params"]:
            state = optimizer.state.get(p, {})
            if not state or "exp_avg_sq" not in state:
                values.append(torch.zeros_like(p).reshape(-1))
                continue
            bias_correction2 = 1 - beta2 ** state["step"]
            values.append((state["exp_avg_sq"] / bias_correction2).reshape(-1))
    return torch.cat(values) if values else torch.tensor([])
