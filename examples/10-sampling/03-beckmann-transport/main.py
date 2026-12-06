"""
10-sampling/03-beckmann-transport: Beckmann Transport Models (BTM) on a
weighted atomic target, sampled three ways.

1. Autonomous flow. Train a time-blind field ``b(x)`` with the ordinary
   flow-matching loss (`TimeUnconditionedFlowMatchingLoss`) on the
   `SelfStoppingInterpolant`, whose velocity vanishes at the data, then follow
   ``dx/dt = b(x)`` with `AutonomousFlowSolver` until ``|b|`` drops below a
   threshold or the step budget runs out.
2. Equilibrium Matching baseline. Same straight path, but the target is
   rescaled by an independent schedule ``c(gamma) = (1 - gamma)^0.8`` (the
   paper's Section 3 setting). That is no longer the
   path velocity, so the endpoint weights can be biased.
3. Direct endpoint map. Learn ``T(x)`` with `BeckmannMapLoss` (stop-gradient
   JVP target plus boundary penalty) and sample in 1 or 3 network evaluations
   with `EndpointMapSolver`.

The target is 5 atoms with weights (0.30, 0.30, 0.15, 0.15, 0.10), so mass
allocation errors are easy to read. Atoms have codimension 2 in R^2, as the
theory requires. Numbers vary with seed and training budget; the guarantees
are population results, not properties of this short run.

Run: python examples/10-sampling/03-beckmann-transport/main.py
"""

import torch
import torch.nn as nn

from deltaflow.core import BaseEquilibriumField
from deltaflow.interpolants import EquilibriumInterpolant, SelfStoppingInterpolant
from deltaflow.losses import (
    BeckmannMapLoss,
    EquilibriumMatchingLoss,
    TimeUnconditionedFlowMatchingLoss,
)
from deltaflow.models import TimeBlindVelocityField
from deltaflow.solvers import AutonomousFlowSolver, EndpointMapSolver, EquilibriumSolver

ANGLES = torch.arange(5) * (2 * torch.pi / 5)
ATOMS = 2.5 * torch.stack([ANGLES.cos(), ANGLES.sin()], dim=1)
WEIGHTS = torch.tensor([0.30, 0.30, 0.15, 0.15, 0.10])


def sample_atoms(n: int) -> torch.Tensor:
    return ATOMS[torch.multinomial(WEIGHTS, n, replacement=True)]


def mlp(dim: int = 2, hidden: int = 128) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(dim, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, dim),
    )


class PowerScheduleEqM(EquilibriumInterpolant):
    """EqM target with the paper's schedule ``c(gamma) = (1 - gamma)^0.8``."""

    def equilibrium_coefficient(self, gamma: torch.Tensor) -> torch.Tensor:
        return (1.0 - gamma).clamp_min(0.0) ** 0.8


class TimeFree(BaseEquilibriumField):
    """``f(x)`` with no time input, for the EqM baseline and the map ``T``."""

    def __init__(self):
        super().__init__()
        self.net = mlp()

    def forward(self, x: torch.Tensor, **cond) -> torch.Tensor:
        return self.net(x)


def fit(model, loss_fn, steps: int, lr: float = 2e-3, batch: int = 512) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        loss = loss_fn(model, sample_atoms(batch))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()


def report(name: str, x: torch.Tensor) -> None:
    dist = torch.cdist(x, ATOMS)
    nearest = dist.argmin(dim=1)
    mass = torch.bincount(nearest, minlength=len(ATOMS)).float() / len(x)
    mae = (mass - WEIGHTS).abs().mean().item()
    miss = dist.min(dim=1).values.median().item()
    masses = ", ".join(f"{m:.2f}" for m in mass.tolist())
    print(f"{name:<22} mass=[{masses}]  MAE={mae:.3f}  median dist={miss:.3f}")


def main():
    torch.manual_seed(0)
    path = SelfStoppingInterpolant(breakpoint=0.5)
    x0 = torch.randn(4000, 2)
    print(f"{'target':<22} mass=[{', '.join(f'{w:.2f}' for w in WEIGHTS.tolist())}]")

    # 1. Autonomous BTM drift: plain FM regression onto the path velocity.
    b = TimeBlindVelocityField(mlp())
    fit(b, TimeUnconditionedFlowMatchingLoss(interpolant=path), steps=3000)
    flow = AutonomousFlowSolver(b, dt=0.05, method="heun")
    x_flow, info = flow.sample(
        x0, n_steps=300, stop_tol=0.05, return_info=True, show_progress=False
    )
    report("BTM autonomous flow", x_flow)
    print(
        f"{'':<22} stopped {info.stopped.float().mean():.1%} of samples, "
        f"mean NFE {info.n_evals.float().mean():.0f} (budget 600)"
    )

    # 2. EqM: same straight path, independently scaled target c(gamma)(x1 - x0).
    eqm = TimeFree()
    fit(eqm, EquilibriumMatchingLoss(interpolant=PowerScheduleEqM()), steps=3000)
    x_eqm = EquilibriumSolver(eqm, step_size=0.05).sample(x0, n_steps=500, show_progress=False)
    report("EqM gradient descent", x_eqm)

    # 3. Direct endpoint map: stop-gradient JVP target + boundary penalty.
    T = TimeFree()
    fit(T, BeckmannMapLoss(interpolant=path, boundary_weight=1.0), steps=3000, lr=1e-3)
    sampler = EndpointMapSolver(T)
    report("BTM map, 1 NFE", sampler.sample(x0, n_iters=1))
    report("BTM map, 3 NFE", sampler.sample(x0, n_iters=3))


if __name__ == "__main__":
    main()
