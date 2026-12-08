"""Tests for Drifting Models (Deng et al., 2026)."""

import pytest
import torch
import torch.nn as nn

from deltaflow.losses import DriftingLoss, drifting_field
from deltaflow.solvers import EndpointMapSolver


def _alg2(x, y_pos, y_neg, temperature, exclude_self=False):
    """Literal transcription of Alg. 2 of the paper."""
    dist_pos = torch.cdist(x, y_pos)
    dist_neg = torch.cdist(x, y_neg)
    if exclude_self:
        dist_neg = dist_neg + torch.eye(x.shape[0]) * 1e6
    logit = torch.cat([-dist_pos / temperature, -dist_neg / temperature], dim=1)
    a = (logit.softmax(dim=-1) * logit.softmax(dim=-2)).sqrt()
    a_pos, a_neg = a[:, : y_pos.shape[0]], a[:, y_pos.shape[0] :]
    w_pos = a_pos * a_neg.sum(dim=1, keepdim=True)
    w_neg = a_neg * a_pos.sum(dim=1, keepdim=True)
    return w_pos @ y_pos - w_neg @ y_neg


def _self_mask(n, n_pos):
    log_w = torch.zeros(n, n_pos + n)
    log_w[:, n_pos:] = torch.where(torch.eye(n, dtype=torch.bool), -torch.inf, 0.0)
    return log_w


class Fn(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **cond):
        return self.fn(x, **cond)


def test_field_matches_algorithm_2():
    torch.manual_seed(0)
    x, y_pos, y_neg = torch.randn(6, 3), torch.randn(5, 3), torch.randn(4, 3)
    v = drifting_field(x, y_pos, y_neg, 0.7)
    torch.testing.assert_close(v, _alg2(x, y_pos, y_neg, 0.7))


def test_field_self_exclusion_matches_algorithm_2():
    torch.manual_seed(1)
    x, y_pos = torch.randn(5, 2), torch.randn(7, 2)
    v = drifting_field(x, y_pos, x, 0.5, log_weight=_self_mask(5, 7))
    torch.testing.assert_close(v, _alg2(x, y_pos, x, 0.5, exclude_self=True))
    assert torch.isfinite(v).all()


def test_field_is_antisymmetric_and_zero_at_equilibrium():
    torch.manual_seed(2)
    x, a, b = torch.randn(8, 3), torch.randn(6, 3), torch.randn(6, 3)
    torch.testing.assert_close(drifting_field(x, a, b, 1.0), -drifting_field(x, b, a, 1.0))
    torch.testing.assert_close(drifting_field(x, a, a, 1.0), torch.zeros_like(x))


def test_field_batches_over_leading_dims():
    torch.manual_seed(3)
    x, y_pos, y_neg = torch.randn(4, 6, 2), torch.randn(4, 5, 2), torch.randn(4, 3, 2)
    v = drifting_field(x, y_pos, y_neg, 0.3)
    for i in range(4):
        torch.testing.assert_close(v[i], drifting_field(x[i], y_pos[i], y_neg[i], 0.3))


def test_field_points_toward_positives():
    x = torch.zeros(1, 2)
    v = drifting_field(x, torch.tensor([[1.0, 0.0]]), torch.tensor([[-1.0, 0.0]]), 1.0)
    assert v[0, 0] > 0 and v[0, 1].abs() < 1e-6


def test_loss_value_is_mean_square_drift_without_gradient_through_it():
    torch.manual_seed(4)
    x1 = torch.randn(16, 2) + 3.0
    noise = torch.randn(16, 2)
    shift = nn.Parameter(torch.zeros(2))
    gen = Fn(lambda z: z + shift)
    loss_fn = DriftingLoss(temperatures=1.0, normalize=False)
    loss = loss_fn(gen, x1, noise=noise)

    x = noise.detach()
    v = drifting_field(x, x1, x, 1.0, log_weight=_self_mask(16, 16))
    torch.testing.assert_close(loss, v.pow(2).mean())

    loss.backward()
    # d/dshift mean||x - sg(x + V)||^2 = -2 mean_n V_n / D: V is treated as a constant.
    torch.testing.assert_close(shift.grad, -2 * v.mean(dim=0) / 2)


def test_normalized_loss_matches_manual_computation():
    torch.manual_seed(5)
    x1, noise = torch.randn(12, 4) * 5, torch.randn(12, 4)
    taus = (0.05, 0.2)
    loss = DriftingLoss(temperatures=taus)(Fn(lambda z: z), x1, noise=noise)

    log_w = _self_mask(12, 12)
    dist = torch.cdist(noise, torch.cat([x1, noise]))
    keep = log_w.isfinite()
    scale = dist[keep].mean() / 2.0
    drift = 0
    for tau in taus:
        v = drifting_field(noise / scale, x1 / scale, noise / scale, tau * 2.0, log_weight=log_w)
        drift = drift + v / v.pow(2).mean().sqrt()
    torch.testing.assert_close(loss, drift.pow(2).mean())


def test_feature_fn_receives_gradient_and_terms_are_summed():
    torch.manual_seed(6)
    x1 = torch.randn(10, 2)
    proj = nn.Linear(2, 3)
    gen = nn.Linear(2, 2)
    loss_fn = DriftingLoss(
        feature_fn=lambda x: {"a": proj(x), "b": x.unsqueeze(-1).repeat(1, 1, 4)}
    )
    terms = loss_fn.loss_terms(gen, x1)
    assert set(terms) == {"loss", "raw", "a", "b"}
    torch.testing.assert_close(terms["loss"], terms["raw"] + terms["a"] + terms["b"])
    terms["loss"].backward()
    assert gen.weight.grad is not None and gen.weight.grad.abs().sum() > 0
    assert proj.weight.grad is not None


def test_group_key_equals_per_group_computation():
    torch.manual_seed(7)
    x1, noise = torch.randn(8, 2), torch.randn(8, 2)
    labels = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0])
    gen = Fn(lambda z, y: z)
    loss_fn = DriftingLoss(temperatures=0.5, normalize=False, group_key="y")
    loss = loss_fn(gen, x1, noise=noise, y=labels)

    sq = torch.zeros(8, 2)
    for c in (0, 1):
        m = labels == c
        x = noise[m]
        sq[m] = drifting_field(x, x1[m], x, 0.5, log_weight=_self_mask(4, 4)).pow(2)
    torch.testing.assert_close(loss, sq.mean())


def test_guidance_weight_shifts_equilibrium():
    torch.manual_seed(8)
    x1, noise, unc = torch.randn(6, 2), torch.randn(6, 2), torch.randn(5, 2)
    gamma = 0.4
    loss_fn = DriftingLoss(temperatures=0.5, normalize=False)
    loss = loss_fn(Fn(lambda z: z), x1, noise=noise, unconditional=unc, guidance=gamma)

    w = gamma * 5 / (5 * (1 - gamma))
    log_w = torch.cat([_self_mask(6, 6), torch.full((6, 5), torch.tensor(w).log().item())], dim=1)
    v = drifting_field(noise, x1, torch.cat([noise, unc]), 0.5, log_weight=log_w)
    torch.testing.assert_close(loss, v.pow(2).mean())
    # gamma = 0 drops the unconditional negatives entirely.
    torch.testing.assert_close(
        loss_fn(Fn(lambda z: z), x1, noise=noise, unconditional=unc, guidance=0.0),
        loss_fn(Fn(lambda z: z), x1, noise=noise),
    )


def test_invalid_arguments():
    with pytest.raises(ValueError):
        DriftingLoss(temperatures=())
    with pytest.raises(ValueError):
        DriftingLoss(include_raw=False)
    with pytest.raises(ValueError):
        DriftingLoss()(Fn(lambda z: z[:, :1]), torch.randn(4, 2))
    with pytest.raises(ValueError):
        DriftingLoss()(
            Fn(lambda z: z), torch.randn(4, 2), unconditional=torch.randn(3, 2), guidance=1.0
        )


def test_short_training_moves_collapsed_generator_to_both_modes():
    torch.manual_seed(9)
    centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])
    gen = nn.Sequential(
        nn.Linear(2, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2)
    )
    with torch.no_grad():
        gen[-1].weight.mul_(0.01)
        gen[-1].bias.zero_()
    opt = torch.optim.Adam(gen.parameters(), lr=2e-3)
    loss_fn = DriftingLoss()
    for _ in range(500):
        x1 = centers[torch.randint(0, 2, (256,))] + 0.2 * torch.randn(256, 2)
        opt.zero_grad()
        loss_fn(gen, x1).backward()
        opt.step()

    with torch.no_grad():
        x = EndpointMapSolver(gen).sample(torch.randn(1024, 2), n_iters=1)
    left, right = (x[:, 0] < 0).float().mean(), (x[:, 0] > 0).float().mean()
    assert left > 0.4 and right > 0.4
    dist = torch.cdist(x, centers).min(dim=1).values
    assert dist.median() < 0.4
