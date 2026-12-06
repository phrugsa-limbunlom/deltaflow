"""Self-stopping straight interpolant for Beckmann Transport Models."""

from typing import Optional, Tuple

import torch

from ..core.base_interpolant import BaseInterpolant
from ..utils.tensor import broadcast_time


class SelfStoppingInterpolant(BaseInterpolant):
    r"""Straight interpolant whose velocity vanishes at the data endpoint.

    The path stays on the segment between \(x_0\) and \(x_1\) but follows a
    \(C^1\) clock \(\alpha_s\) that is linear before a breakpoint \(s_c\) and
    quadratic after it (Appendix G of the BTM paper),

    \[
    \alpha_s =
    \begin{cases}
        1 - \dfrac{2s}{1 + s_c}, & 0 \le s \le s_c, \\[4pt]
        \dfrac{(1-s)^2}{1 - s_c^2}, & s_c < s \le 1,
    \end{cases}
    \qquad
    I_s = \alpha_s\,x_0 + (1-\alpha_s)\,x_1,
    \qquad
    \dot I_s = \dot\alpha_s\,(x_0 - x_1).
    \]

    Because \(\dot\alpha_1 = 0\), a time-blind field trained on this path with
    `TimeUnconditionedFlowMatchingLoss` (the autonomous BTM drift \(b\)) tends
    to zero at the data support, roughly as \(\operatorname{dist}(x, M_1)^{1/2}\)
    near it. A threshold on \(|b(x)|\) is then a meaningful stopping rule for
    `AutonomousFlowSolver`. With the plain `LinearInterpolant` the drift keeps
    magnitude of order one near the data and that rule is not available.

    Unlike the Equilibrium Matching target \(c(\gamma)(x_1 - x_0)\), the
    schedule here is part of the path, so the regression target is still the
    true path velocity and the flow-matching divergence condition is kept.

    References:
        Cheuk-Kit et al., "Beckmann Transport Models: From Autonomous Flows to
        One-Step Maps" (2026), https://arxiv.org/abs/2608.01692.

    **Notation.** Following the paper, \(s\) is the path parameter and \(t\) is
    reserved for the autonomous ODE time, so `interpolate` names its second
    argument ``s`` (as `EquilibriumInterpolant` names it ``gamma``).

    Args:
        breakpoint: \(s_c \in (0, 1)\). As \(s_c \to 1\) the path approaches
            `LinearInterpolant`, as \(s_c \to 0\) the quadratic schedule.
    """

    def __init__(self, breakpoint: float = 0.5):
        if not 0.0 < breakpoint < 1.0:
            raise ValueError(f"breakpoint must lie in (0, 1), got {breakpoint}")
        self.breakpoint = breakpoint

    def alpha(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the noise coefficient \\(\\alpha_s\\) and its derivative."""
        sc = self.breakpoint
        linear = s <= sc
        alpha = torch.where(linear, 1 - 2 * s / (1 + sc), (1 - s) ** 2 / (1 - sc**2))
        d_alpha = torch.where(linear, torch.full_like(s, -2 / (1 + sc)), -2 * (1 - s) / (1 - sc**2))
        return alpha, d_alpha

    def interpolate(
        self, x1: torch.Tensor, s: torch.Tensor, x0: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Return \((I_s, \dot I_s)\) for path parameters ``s`` of shape ``(B,)``.

        ``s`` fills the `BaseInterpolant` time slot but is the BTM path
        parameter, \(0\) at noise and \(1\) at data. It is not the autonomous
        sampling time \(t \in [0, \infty)\) of \(\dot X_t = b(X_t)\) used by
        `AutonomousFlowSolver`, which never sees ``s``.
        """
        if x0 is None:
            x0 = torch.randn_like(x1)
        alpha, d_alpha = self.alpha(s)
        alpha, d_alpha = broadcast_time(alpha, x1), broadcast_time(d_alpha, x1)
        x_s = alpha * x0 + (1 - alpha) * x1
        target_v = d_alpha * (x0 - x1)
        return x_s, target_v


__all__ = ["SelfStoppingInterpolant"]
