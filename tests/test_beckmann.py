import pytest
import torch
import torch.nn as nn

from deltaflow.interpolants import LinearInterpolant, SelfStoppingInterpolant
from deltaflow.losses import BeckmannMapLoss, TimeUnconditionedFlowMatchingLoss
from deltaflow.models import TimeBlindVelocityField
from deltaflow.solvers import AutonomousFlowSolver, EndpointMapSolver


class Fn(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **cond):
        return self.fn(x)


def _draws(x1, seed, interpolant=None):
    """Replicate the loss's internal draws of ``s`` and ``x0``."""
    torch.manual_seed(seed)
    s = torch.rand(x1.shape[0])
    return (interpolant or LinearInterpolant()).interpolate(x1, s)


@pytest.mark.parametrize("lam", [0.0, 0.7])
def test_map_loss_matches_analytic_linear_map(lam):
    # T(x) = W x: the JVP along v is W v, so the stopped transport term has
    # value mean(|W v|^2) and gradient -2/(N d) sum (W v) I^T, unlike the
    # residual gradient +2/(N d) sum (W v) v^T.
    torch.manual_seed(0)
    n, d = 16, 3
    lin = nn.Linear(d, d, bias=False)
    x1 = torch.randn(n, d)
    loss_fn = BeckmannMapLoss(boundary_weight=lam)

    torch.manual_seed(1)
    terms = loss_fn.loss_terms(lin, x1)
    terms["loss"].backward()

    x_s, v = _draws(x1, seed=1)
    W = lin.weight.detach()
    jv = v @ W.T
    resid = x1 @ W.T - x1
    assert torch.allclose(terms["transport"], jv.pow(2).mean(), atol=1e-6)
    assert torch.allclose(terms["boundary"], resid.pow(2).mean(), atol=1e-6)
    grad = -2 / (n * d) * jv.T @ x_s + lam * 2 / (n * d) * resid.T @ x1
    assert torch.allclose(lin.weight.grad, grad, atol=1e-6)


def test_map_loss_gradient_flows_only_through_prediction_and_boundary():
    torch.manual_seed(0)
    lin = nn.Linear(2, 2, bias=False)
    x1 = torch.randn(8, 2)
    loss_fn = BeckmannMapLoss(boundary_weight=0.0)
    terms = loss_fn.loss_terms(lin, x1)
    assert terms["loss"].requires_grad and terms["boundary"].requires_grad

    (g_transport,) = torch.autograd.grad(terms["transport"], lin.weight, retain_graph=True)
    (g_boundary,) = torch.autograd.grad(terms["boundary"], lin.weight)
    assert g_transport.abs().sum() > 0 and g_boundary.abs().sum() > 0


def test_map_loss_is_stationary_at_exact_endpoint_map():
    # Single-atom target c: the exact endpoint map is T(x) = c. Parametrise
    # T(x) = c + A x with A = 0, Theorem 3 says the update vanishes there.
    torch.manual_seed(0)
    c = torch.tensor([1.5, -0.5])
    A = nn.Linear(2, 2, bias=False)
    nn.init.zeros_(A.weight)
    model = Fn(lambda x: c + A(x))
    loss = BeckmannMapLoss(boundary_weight=1.0)(model, c.expand(32, 2).clone())
    loss.backward()
    assert loss.item() == 0.0
    assert torch.count_nonzero(A.weight.grad) == 0


def test_map_loss_forwards_conditioning_and_shapes():
    seen = []

    class CondMap(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 1, 3, padding=1)

        def forward(self, x, y=None):
            seen.append(y)
            return self.conv(x) + y.view(-1, 1, 1, 1)

    y = torch.arange(4.0)
    loss = BeckmannMapLoss(interpolant=SelfStoppingInterpolant())(
        CondMap(), torch.randn(4, 1, 6, 6), y=y
    )
    loss.backward()
    assert loss.dim() == 0 and len(seen) == 2 and all(s is y for s in seen)


def test_map_loss_rejects_negative_boundary_weight():
    with pytest.raises(ValueError):
        BeckmannMapLoss(boundary_weight=-1.0)


def test_self_stopping_interpolant_is_c1_and_stops():
    interp = SelfStoppingInterpolant(breakpoint=0.4)
    s = torch.tensor([0.0, 0.4 - 1e-6, 0.4 + 1e-6, 1.0])
    alpha, d_alpha = interp.alpha(s)
    assert torch.allclose(alpha[[0, 3]], torch.tensor([1.0, 0.0]))
    assert torch.allclose(alpha[1], alpha[2], atol=1e-5)
    assert torch.allclose(d_alpha[1], d_alpha[2], atol=1e-5)
    assert d_alpha[3] == 0

    x0, x1 = torch.randn(5, 3), torch.randn(5, 3)
    t = torch.rand(5, dtype=torch.float64)
    h = 1e-6
    xp, v = interp.interpolate(x1.double(), t, x0=x0.double())
    xq, _ = interp.interpolate(x1.double(), t + h, x0=x0.double())
    assert torch.allclose((xq - xp) / h, v, atol=1e-4)
    with pytest.raises(ValueError):
        SelfStoppingInterpolant(breakpoint=1.0)


def test_time_unconditioned_loss_reuses_self_stopping_path():
    field = TimeBlindVelocityField(nn.Linear(3, 3))
    loss = TimeUnconditionedFlowMatchingLoss(interpolant=SelfStoppingInterpolant())(
        field, torch.randn(8, 3)
    )
    loss.backward()
    assert loss.dim() == 0


def test_autonomous_solver_fixed_horizon_matches_closed_form():
    x = torch.randn(4, 2)
    field = TimeBlindVelocityField(Fn(lambda z: -z))
    out = AutonomousFlowSolver(field, dt=0.1).sample(x, n_steps=10, show_progress=False)
    assert torch.allclose(out, x * 0.9**10)
    heun = AutonomousFlowSolver(field, dt=0.1, method="heun")
    out = heun.sample(x, n_steps=10, show_progress=False)
    assert torch.allclose(out, x * (1 - 0.1 + 0.005) ** 10)


def test_autonomous_solver_stops_on_vanishing_drift():
    # b(x) = -x vanishes on the target {0}; samples freeze once |b| < tol.
    x = torch.tensor([[1.0, 0.0], [0.01, 0.0]])
    solver = AutonomousFlowSolver(Fn(lambda z: -z), dt=0.5)
    out, info = solver.sample(x, n_steps=50, stop_tol=0.05, return_info=True, show_progress=False)
    assert info.stopped.all()
    assert info.n_evals.tolist() == [5, 1]
    assert (info.residual < 0.05).all()
    assert torch.equal(out[1], x[1])


def test_autonomous_solver_reports_non_convergence():
    # A constant drift never vanishes, so the budget is exhausted.
    solver = AutonomousFlowSolver(Fn(lambda z: torch.ones_like(z)), dt=0.1, method="heun")
    x = torch.zeros(3, 2)
    out, info = solver.sample(x, n_steps=7, stop_tol=1e-3, return_info=True, show_progress=False)
    assert not info.stopped.any()
    assert info.n_evals.tolist() == [14, 14, 14]
    assert torch.allclose(out, torch.full_like(x, 0.7))


def test_autonomous_solver_stop_fn():
    solver = AutonomousFlowSolver(Fn(lambda z: torch.ones_like(z)), dt=1.0)
    x = torch.tensor([[0.0], [-10.0]])
    out, info = solver.sample(
        x, n_steps=3, stop_fn=lambda z: z[:, 0] >= 2.0, return_info=True, show_progress=False
    )
    assert out[:, 0].tolist() == [2.0, -7.0]
    assert info.stopped.tolist() == [True, False]


def test_map_solver_one_step_and_iterated():
    x = torch.randn(5, 3)
    halve = Fn(lambda z: 0.5 * z)
    solver = EndpointMapSolver(halve)
    assert torch.equal(solver.sample(x), 0.5 * x)
    assert torch.allclose(solver.sample(x, n_iters=3), x / 8)

    out, info = solver.sample(x, n_iters=100, tol=1e-3, return_info=True)
    assert info.stopped.all() and (info.n_evals < 100).all()
    assert out.abs().max() < 1e-2

    shift = EndpointMapSolver(Fn(lambda z: z + 1.0))
    out, info = shift.sample(x, n_iters=4, tol=1e-3, return_info=True)
    assert not info.stopped.any() and torch.allclose(out, x + 4.0)
    with pytest.raises(ValueError):
        solver.sample(x, n_iters=0)
