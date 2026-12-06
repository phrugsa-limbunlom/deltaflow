"""Bounded endpoint samplers for Beckmann Transport Models."""

from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple, Union

import torch
from tqdm import tqdm

from ..core.base_solver import BaseSolver


@dataclass
class EndpointSampleInfo:
    """Per-sample diagnostics returned with ``return_info=True``.

    Attributes:
        n_evals: number of model evaluations spent on each sample before it
            stopped (or the budget ran out), shape ``(B,)``.
        stopped: ``True`` where the stopping rule fired within the budget,
            shape ``(B,)``. ``False`` means the budget was exhausted, it is not
            evidence that the sample failed to reach the target.
        residual: last measured stopping statistic per sample, shape ``(B,)``
            (RMS drift for `AutonomousFlowSolver`, RMS update size for
            `EndpointMapSolver`). ``NaN`` where none was measured.
    """

    n_evals: torch.Tensor
    stopped: torch.Tensor
    residual: torch.Tensor


def _rms(x: torch.Tensor) -> torch.Tensor:
    """Per-sample root-mean-square over all non-batch dimensions."""
    return x.flatten(1).pow(2).mean(dim=1).sqrt()


def _where(mask: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.where(mask.view(-1, *([1] * (a.dim() - 1))), a, b)


class AutonomousFlowSolver(BaseSolver):
    r"""Integrate an autonomous (time-independent) field toward its endpoint.

    Samples from a Beckmann Transport Model by following the characteristics
    of a learned drift, \(\dot X_t = b(X_t)\), from \(X_0 \sim \mu_0\). Under
    the paper's assumptions the trajectory hits the target in finite
    autonomous time \(\tau(x_0)\) and stays frozen there, so the endpoint
    \(T(x_0)\) is distributed as the target.

    There is no fixed \([0, 1]\) interval: computation is bounded by
    ``n_steps`` steps of size ``dt`` (horizon ``n_steps * dt``), and each
    sample can be frozen early by a stopping rule.

    - ``stop_tol``: stop when the per-sample RMS of \(b(x)\) drops below the
      threshold. This is meaningful for self-stopping paths
      (`SelfStoppingInterpolant`, \(\dot I_1 = 0\)) whose drift vanishes on the
      target. For the plain linear path \(|b| \asymp 1\) near the target and
      Euler steps chatter around it instead, so rely on the horizon (or
      ``stop_fn``) there.
    - ``stop_fn``: user predicate ``stop_fn(x) -> bool tensor (B,)``, e.g. a
      distance-to-target test on a toy problem.

    A finite horizon does not guarantee that a trajectory reached the target,
    and a learned field only approximates the population drift. Use
    ``return_info=True`` to see which samples stopped.

    The model is called as ``model(x, **cond)`` (no time argument), which
    `TimeBlindVelocityField` and `BaseEquilibriumField` subclasses support.
    For time-conditioned fields evaluated on a fixed interval, use
    `EulerSolver` / `HeunSolver` instead.

    References:
        Cheuk-Kit et al., "Beckmann Transport Models: From Autonomous Flows to
        One-Step Maps" (2026), https://arxiv.org/abs/2608.01692.

    Args:
        model: autonomous drift ``model(x, **cond) -> velocity``.
        dt: integration step size in autonomous time.
        method: ``"euler"`` (1 evaluation per step) or ``"heun"`` (2).
    """

    def __init__(self, model: Callable, dt: float = 0.05, method: str = "euler"):
        super().__init__(model, time_scale=1.0)
        if method not in ("euler", "heun"):
            raise ValueError(f"method must be 'euler' or 'heun', got {method!r}")
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")
        self.dt = dt
        self.method = method

    def velocity(self, x: torch.Tensor, t: float = 0.0, **cond) -> torch.Tensor:
        """Evaluate the autonomous drift ``b(x)`` (``t`` is ignored)."""
        return self.model(x, **cond)

    def _advance(self, x: torch.Tensor, v: torch.Tensor, dt: float, **cond) -> torch.Tensor:
        x_euler = x + dt * v
        if self.method == "euler":
            return x_euler
        return x + 0.5 * dt * (v + self.velocity(x_euler, **cond))

    def step(self, x: torch.Tensor, t: float, dt: float, **cond) -> torch.Tensor:
        """One step of size ``dt`` (``t`` is ignored, the field is autonomous)."""
        return self._advance(x, self.velocity(x, **cond), dt, **cond)

    @torch.no_grad()
    def sample(
        self,
        x: torch.Tensor,
        n_steps: int = 100,
        dt: Optional[float] = None,
        stop_tol: Optional[float] = None,
        stop_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        return_info: bool = False,
        show_progress: bool = True,
        **cond: Any,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, EndpointSampleInfo]]:
        """Follow the drift for at most ``n_steps`` steps.

        Args:
            x: source samples \\(x_0 \\sim \\mu_0\\).
            n_steps: maximum number of steps (the compute budget).
            dt: overrides ``self.dt`` for this call.
            stop_tol: freeze a sample once the RMS of ``b(x)`` is below this.
            stop_fn: freeze samples where ``stop_fn(x)`` is ``True``.
            return_info: also return an `EndpointSampleInfo`.
            show_progress: display a tqdm progress bar.
            **cond: extra keyword arguments forwarded to the model.
        """
        dt = self.dt if dt is None else dt
        batch = x.shape[0]
        active = torch.ones(batch, dtype=torch.bool, device=x.device)
        n_evals = torch.zeros(batch, dtype=torch.long, device=x.device)
        residual = torch.full((batch,), float("nan"), device=x.device)
        evals_per_step = 1 if self.method == "euler" else 2

        steps = tqdm(
            range(n_steps), desc=type(self).__name__, leave=False, disable=not show_progress
        )
        for _ in steps:
            if stop_fn is not None:
                active &= ~stop_fn(x).to(device=x.device, dtype=torch.bool)
            if not active.any():
                break
            v = self.velocity(x, **cond)
            n_evals += active.long()
            if stop_tol is not None:
                drift = _rms(v)
                residual = torch.where(active, drift, residual)
                active &= drift >= stop_tol
                if not active.any():
                    break
            x = _where(active, self._advance(x, v, dt, **cond), x)
            n_evals += active.long() * (evals_per_step - 1)

        if not return_info:
            return x
        if stop_fn is not None:
            active &= ~stop_fn(x).to(device=x.device, dtype=torch.bool)
        return x, EndpointSampleInfo(n_evals=n_evals, stopped=~active, residual=residual)


class EndpointMapSolver(BaseSolver):
    r"""One-step (and optionally iterated) generation with a learned endpoint map.

    Evaluates a map \(T_\theta\) trained with `BeckmannMapLoss`. The default
    ``n_iters=1`` is a single network evaluation, \(x_1 = T_\theta(x_0)\).
    Larger ``n_iters`` composes the map, \(T_\theta^{\circ k}(x_0)\). The exact
    endpoint map is idempotent (it fixes the target, \(T \circ T = T\)), so
    for it iteration changes nothing. For a partially trained network the
    paper reports that a few iterates can sharpen samples, but a learned map
    is not guaranteed to be a flow map, so extra iterations may also not help.
    Compare ``n_iters`` values empirically.

    With ``tol``, a sample is frozen once its update RMS
    \(\|T_\theta(x) - x\|\) falls below the threshold (an approximate fixed
    point, consistent with \(T(x_1) = x_1\) on the target).

    The model is called as ``model(x, **cond)``.

    References:
        Cheuk-Kit et al., "Beckmann Transport Models: From Autonomous Flows to
        One-Step Maps" (2026), https://arxiv.org/abs/2608.01692.

    Args:
        model: endpoint map ``model(x, **cond) -> x_end``.
    """

    def __init__(self, model: Callable):
        super().__init__(model, time_scale=1.0)

    def step(self, x: torch.Tensor, t: float = 0.0, dt: float = 0.0, **cond) -> torch.Tensor:
        """Apply the map once (``t`` and ``dt`` are ignored)."""
        return self.model(x, **cond)

    @torch.no_grad()
    def sample(
        self,
        x: torch.Tensor,
        n_iters: int = 1,
        tol: Optional[float] = None,
        return_info: bool = False,
        show_progress: bool = False,
        **cond: Any,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, EndpointSampleInfo]]:
        """Apply the map up to ``n_iters`` times.

        Args:
            x: source samples \\(x_0 \\sim \\mu_0\\).
            n_iters: maximum number of map applications (``1`` = one-step).
            tol: freeze a sample once its update RMS is below this.
            return_info: also return an `EndpointSampleInfo`.
            show_progress: display a tqdm progress bar.
            **cond: extra keyword arguments forwarded to the model.
        """
        if n_iters < 1:
            raise ValueError(f"n_iters must be at least 1, got {n_iters}")
        batch = x.shape[0]
        active = torch.ones(batch, dtype=torch.bool, device=x.device)
        n_evals = torch.zeros(batch, dtype=torch.long, device=x.device)
        residual = torch.full((batch,), float("nan"), device=x.device)

        steps = tqdm(
            range(n_iters), desc=type(self).__name__, leave=False, disable=not show_progress
        )
        for _ in steps:
            x_new = self.step(x, **cond)
            n_evals += active.long()
            update = _rms(x_new - x)
            residual = torch.where(active, update, residual)
            x = _where(active, x_new, x)
            if tol is not None:
                active &= update >= tol
                if not active.any():
                    break

        if not return_info:
            return x
        stopped = ~active if tol is not None else torch.zeros_like(active)
        return x, EndpointSampleInfo(n_evals=n_evals, stopped=stopped, residual=residual)


__all__ = ["AutonomousFlowSolver", "EndpointMapSolver", "EndpointSampleInfo"]
