"""Direct endpoint-map learning for Beckmann Transport Models."""

from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch.func import jvp

from ..core.base_coupling import BaseCoupling
from ..core.base_interpolant import BaseInterpolant
from ..core.base_loss import BaseLoss
from ..interpolants.linear import LinearInterpolant


class BeckmannMapLoss(BaseLoss):
    r"""Stop-gradient objective for learning the BTM endpoint map directly.

    The autonomous BTM flow \(\dot X_t = b(X_t)\) (a time-blind field trained
    with `TimeUnconditionedFlowMatchingLoss`) carries each source point to a
    terminal point \(T(x)\) on the target. That endpoint is constant along
    each characteristic, so \(D T(x)\,b(x) = 0\) away from the target and
    \(T(x_1) = x_1\) on it. Using \(b(x) = \mathbb{E}[\dot I_s \mid I_s = x]\),
    the map is learned without \(b\) (Eq. 21 / Algorithm 2 of the paper):

    \[
    \mathcal{L}(T) =
    \mathbb{E}\bigl\|T(I_s) - \mathrm{sg}\bigl(T(I_s) + D T(I_s)\,\dot I_s\bigr)\bigr\|^2
    + \lambda\,\mathbb{E}\bigl\|T(x_1) - x_1\bigr\|^2 .
    \]

    The directional derivative \(D T(I_s)\,\dot I_s\) is a forward-mode
    Jacobian-vector product (`torch.func.jvp`) computed in the same pass as
    \(T(I_s)\). The stop-gradient covers the *whole* target, so the transport
    term's value is \(\mathbb{E}\|D T\,\dot I_s\|^2\) but its parameter
    gradient is \(-2\,\mathbb{E}[(D T\,\dot I_s)\cdot \partial_\theta T]\).
    This is not the gradient of the residual \(\|D T\,\dot I_s\|^2\), and the
    reported loss value need not decrease monotonically during training.

    **Guarantees.** At population level the stop-gradient update vanishes at
    the true endpoint map (Theorem 3), under the paper's assumptions (a target
    supported on a set of codimension at least two for the FM construction,
    regularity of the flow). That is a stationarity statement only, not
    uniqueness of the fixed point or convergence of neural-network training.

    The ImageNet stabilizers of Appendix J.2 (adaptive weighting, gradient
    balancing, the noisy boundary anchor) are not included; they are empirical
    and outside Theorem 3.

    References:
        Cheuk-Kit et al., "Beckmann Transport Models: From Autonomous Flows to
        One-Step Maps" (2026), https://arxiv.org/abs/2608.01692.

    Args:
        interpolant: path producing \((I_s, \dot I_s)\). Defaults to
            `LinearInterpolant`. Use the same path the autonomous field was
            (or would be) trained on, e.g. `SelfStoppingInterpolant`.
        coupling: optional train-time coupling producing \((x_0, x_1)\) pairs.
        boundary_weight: \(\lambda \ge 0\), weight of the target-boundary
            penalty \(\|T(x_1) - x_1\|^2\). ``0`` disables it.

    The map is called as ``model(x, **cond)`` with no time argument and must
    return a tensor with the shape of ``x``. It must be compatible with
    `torch.func.jvp` (standard layers are; in-place buffer updates such as
    batch-norm running statistics in training mode are not).
    """

    def __init__(
        self,
        interpolant: Optional[BaseInterpolant] = None,
        coupling: Optional[BaseCoupling] = None,
        boundary_weight: float = 1.0,
    ):
        if boundary_weight < 0:
            raise ValueError(f"boundary_weight must be non-negative, got {boundary_weight}")
        self.interpolant = interpolant or LinearInterpolant()
        self.coupling = coupling
        self.boundary_weight = boundary_weight

    def loss_terms(self, model, x1: torch.Tensor, **cond) -> Dict[str, torch.Tensor]:
        """Return ``{"loss", "transport", "boundary"}`` scalar tensors.

        ``loss = transport + boundary_weight * boundary``. ``boundary`` is
        computed (and differentiable) even when ``boundary_weight == 0``.
        """
        x0 = None
        if self.coupling is not None:
            x0, x1 = self.coupling.sample_pair(x1)
        s = torch.rand(x1.shape[0], device=x1.device)
        x_s, v_s = self.interpolant.interpolate(x1, s, x0=x0)

        pred, directional = jvp(lambda x: model(x, **cond), (x_s,), (v_s,))
        target = (pred + directional).detach()
        transport = F.mse_loss(pred, target)

        boundary = F.mse_loss(model(x1, **cond), x1)
        loss = transport + self.boundary_weight * boundary
        return {"loss": loss, "transport": transport, "boundary": boundary}

    def __call__(self, model, x1: torch.Tensor, **cond) -> torch.Tensor:
        return self.loss_terms(model, x1, **cond)["loss"]


__all__ = ["BeckmannMapLoss"]
