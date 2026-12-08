"""
20-training/05-drifting-model: Drifting Models, a one-step generator trained
by a kernel drifting field (Deng et al., 2026, arXiv:2602.04770).

1. Unconditional. A generator ``f(noise)`` starts collapsed near the origin.
   `DriftingLoss` regresses each generated sample onto ``sg(x + V)``, where
   ``V`` attracts toward the data batch and repels from the other generated
   samples. Sampling is one network call, wrapped in `EndpointMapSolver` with
   ``n_iters=1``. We report the mass on each mode against the target weights.
2. Class-conditional with guidance. Labels are passed as ``y`` and
   ``group_key="y"`` computes the drift within each class. Real samples of any
   class are added as weighted negatives with mixing rate ``gamma``, which
   targets ``alpha p(x|c) - (alpha - 1) p(x)`` with ``alpha = 1 / (1 - gamma)``.
   Larger ``gamma`` pushes each class away from the others.

With ``normalize=True`` every drift is rescaled to unit RMS, so the training
loss stays near a constant and says nothing about progress. We log the raw
drift ``E|V|^2`` of an unnormalised loss instead. ``V = 0`` at ``q = p``, but a
small raw drift is not a proof that ``q = p``. Numbers vary with seed and
training budget.

Run: python examples/20-training/05-drifting-model/main.py
"""

import torch
import torch.nn as nn

from deltaflow.losses import DriftingLoss
from deltaflow.solvers import EndpointMapSolver

ANGLES = torch.arange(5) * (2 * torch.pi / 5)
MODES = 2.5 * torch.stack([ANGLES.cos(), ANGLES.sin()], dim=1)
WEIGHTS = torch.tensor([0.30, 0.30, 0.15, 0.15, 0.10])
STD = 0.15


def sample_data(n: int):
    labels = torch.multinomial(WEIGHTS, n, replacement=True)
    return MODES[labels] + STD * torch.randn(n, 2), labels


def mlp(d_in: int, d_out: int = 2, hidden: int = 128) -> nn.Sequential:
    net = nn.Sequential(
        nn.Linear(d_in, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, d_out),
    )
    with torch.no_grad():  # collapsed start, all samples near the origin
        net[-1].weight.mul_(0.01)
        net[-1].bias.zero_()
    return net


class ConditionalGenerator(nn.Module):
    def __init__(self, n_classes: int = 5, emb: int = 16):
        super().__init__()
        self.embed = nn.Embedding(n_classes, emb)
        self.net = mlp(2 + emb)

    def forward(self, noise: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([noise, self.embed(y)], dim=-1))


def mode_mass(x: torch.Tensor) -> torch.Tensor:
    nearest = torch.cdist(x, MODES).argmin(dim=1)
    return torch.bincount(nearest, minlength=len(MODES)).float() / len(x)


def train(gen, loss_fn, steps, batch, conditional=False, gamma=0.0):
    monitor = DriftingLoss(temperatures=0.5, normalize=False, group_key=loss_fn.group_key)
    opt = torch.optim.Adam(gen.parameters(), lr=2e-3)
    for step in range(steps):
        x1, y = sample_data(batch)
        kwargs = {}
        if conditional:
            kwargs = dict(y=y, unconditional=sample_data(batch // 4)[0], guidance=gamma)
        opt.zero_grad()
        loss = loss_fn(gen, x1, **kwargs)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            with torch.no_grad():
                raw = monitor(gen, x1, y=y) if conditional else monitor(gen, x1)
            print(f"  step {step:4d}  loss {loss.item():.3f}  raw drift {raw.item():.5f}")


def main():
    torch.manual_seed(0)

    print("1. Unconditional drifting (one network call per sample)")
    gen = mlp(2)
    train(gen, DriftingLoss(), steps=1500, batch=256)
    with torch.no_grad():
        x = EndpointMapSolver(gen).sample(torch.randn(4000, 2), n_iters=1)
    dist = torch.cdist(x, MODES).min(dim=1).values
    print(f"  target mass    {[round(w, 2) for w in WEIGHTS.tolist()]}")
    print(f"  generated mass {[round(w, 2) for w in mode_mass(x).tolist()]}")
    print(f"  median distance to nearest mode {dist.median():.3f} (data {STD * 1.18:.3f})")

    print("\n2. Class-conditional drifting with guidance")
    for gamma in (0.0, 0.5):
        torch.manual_seed(0)
        gen = ConditionalGenerator()
        train(
            gen, DriftingLoss(group_key="y"), steps=1000, batch=256, conditional=True, gamma=gamma
        )
        y = torch.arange(5).repeat_interleave(400)
        with torch.no_grad():
            x = gen(torch.randn(len(y), 2), y=y)
        acc = (torch.cdist(x, MODES).argmin(dim=1) == y).float().mean()
        spread = (x - MODES[y]).norm(dim=1).mean()
        print(
            f"  gamma {gamma:.1f} (alpha {1 / (1 - gamma):.1f})  "
            f"class accuracy {acc:.3f}  mean distance to own mode {spread:.3f}"
        )


if __name__ == "__main__":
    main()
