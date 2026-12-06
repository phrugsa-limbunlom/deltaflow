# Beckmann Transport Models

Beckmann Transport Models (BTM) replace the time-dependent flow-matching ODE
with an **autonomous** one, $\dot X_t = b(X_t)$, and generate by following
each trajectory to its terminal point on the data. The terminal point defines
an **endpoint map** $T$, which can also be learned directly and used for
one-step generation. This page follows
Lee Cheuk-Kit, F. Coeurdoux, Y. Chen, S. Tang, P. Potaptchik, Y. Du,
M. S. Albergo and E. Vanden-Eijnden, *Beckmann Transport Models: From
Autonomous Flows to One-Step Maps* (2026),
[arXiv:2608.01692](https://arxiv.org/abs/2608.01692).

| Piece | DeltaFlow component |
|---|---|
| Autonomous field $b(x)$, trained by FM | `TimeUnconditionedFlowMatchingLoss` + `TimeBlindVelocityField` (reused) |
| Path with $\dot I_1 = 0$ (self-stopping) | `SelfStoppingInterpolant` (or `LinearInterpolant`) |
| Follow $b$ to the endpoint, bounded | `AutonomousFlowSolver` |
| Learn $T$ directly (Eq. 21) | `BeckmannMapLoss` |
| One-step / iterated map sampling | `EndpointMapSolver` |

## The autonomous field

For a straight path $I_s = \alpha_s x_0 + (1-\alpha_s) x_1$ with
$s \sim U[0,1]$, train a field that never sees $s$ (Eq. 5):

$$
\min_b\; \mathbb{E}_{s, x_0, x_1}\bigl\|b(I_s) - \dot I_s\bigr\|^2 .
$$

This is exactly time-unconditioned flow matching, so no new loss is needed.

```python
from deltaflow.interpolants import SelfStoppingInterpolant
from deltaflow.losses import TimeUnconditionedFlowMatchingLoss
from deltaflow.models import TimeBlindVelocityField

path = SelfStoppingInterpolant(breakpoint=0.5)
b = TimeBlindVelocityField(net)                       # net(x, **cond)
loss = TimeUnconditionedFlowMatchingLoss(interpolant=path)(b, x1)
```

The minimiser satisfies $\nabla\cdot(\nu b) = \mu_0 - \mu_1$ (Eq. 7), where
$\nu$ is the occupation density of the path. Under the paper's assumptions
(Proposition 1, including a target supported on a set of **codimension at
least two**) the trajectories reach the target in finite autonomous time and
their endpoints are distributed as $\mu_1$.

## Sampling the flow: bounded, with explicit stopping

There is no $[0, 1]$ interval to integrate over. `AutonomousFlowSolver`
takes at most `n_steps` steps of size `dt` and can freeze each sample early.

```python
from deltaflow.solvers import AutonomousFlowSolver

solver = AutonomousFlowSolver(b, dt=0.05, method="heun")
x, info = solver.sample(torch.randn(n, d), n_steps=300, stop_tol=0.05,
                        return_info=True)
info.stopped   # (B,) bool: stopping rule fired within the budget
info.n_evals   # (B,) model evaluations spent per sample
info.residual  # (B,) last RMS |b(x)| measured
```

Which stopping rule makes sense depends on the path (Section 2.1):

- **Linear path** ($\dot\alpha_1 \neq 0$). $|b| \asymp 1$ near the target, so
  $b$ does not vanish there and an Euler step will chatter around the target
  instead of stopping. Use a fixed horizon, or a problem-specific `stop_fn`.
- **Self-stopping path** (`SelfStoppingInterpolant`, $\dot\alpha_1 = 0$, Appendix
  G). $|b(x)| \asymp \operatorname{dist}(x, M_1)^{1/2} \to 0$, so a threshold
  `stop_tol` on the RMS of $b$ is a practical stopping rule. The hitting time
  is still finite.

A finite budget never guarantees that a trajectory reached the target, and a
learned $b$ only approximates the population drift. `info.stopped == False`
means the budget ran out, not that the sample is wrong. Check it.

## Learning the endpoint map directly

The endpoint is constant along characteristics (Theorem 2):

$$
D T(x)\,b(x) = 0 \quad (x \notin M_1), \qquad T(x_1) = x_1 \quad (x_1 \in M_1).
$$

Since $b(x) = \mathbb{E}[\dot I_s \mid I_s = x]$, $T$ is learned without $b$
from the stop-gradient objective (Eq. 21, Algorithm 2):

$$
\mathcal{L}(T)=\mathbb{E}\bigl\|T(I_s)-\mathrm{sg}\bigl(T(I_s)+D T(I_s)\,\dot I_s\bigr)\bigr\|^2
  +\lambda\,\mathbb{E}\bigl\|T(x_1)-x_1\bigr\|^2 .
$$

```python
from deltaflow.losses import BeckmannMapLoss

loss_fn = BeckmannMapLoss(interpolant=path, boundary_weight=1.0)
terms = loss_fn.loss_terms(T, x1)   # {"loss", "transport", "boundary"}
terms["loss"].backward()
```

- $D T(I_s)\,\dot I_s$ is a forward-mode JVP (`torch.func.jvp`), computed in
  the same forward pass as $T(I_s)$. The map must be JVP-compatible (standard
  layers are; training-mode batch norm is not).
- `sg` covers the **whole** target. The transport gradient is
  $-2\,\mathbb{E}[(D T\,\dot I_s)\cdot\partial_\theta T(I_s)]$, which is **not**
  the gradient of the residual $\|D T\,\dot I_s\|^2$, even though the
  reported transport value equals that residual. Do not expect the value to
  decrease monotonically.
- `boundary_weight` is $\lambda$. The boundary term is an ordinary trainable
  regression.

### One-step and iterated inference

```python
from deltaflow.solvers import EndpointMapSolver

sampler = EndpointMapSolver(T)
x1 = sampler.sample(x0)                       # one network evaluation
x3 = sampler.sample(x0, n_iters=3)            # T(T(T(x0)))
x, info = sampler.sample(x0, n_iters=10, tol=1e-3, return_info=True)
```

The exact map is idempotent ($T\circ T = T$), so iteration changes nothing for
it. The paper reports that iterating a **partially trained** network sharpens
samples (ImageNet FID 17.58 at 1 NFE, 16.53 at 5), but a learned map is not a
flow map, so more iterations are not guaranteed to help. Compare a few values
of `n_iters`. With `tol`, a sample stops once its update RMS
$\|T(x) - x\|$ is below the threshold (an approximate fixed point).

## Comparison with Equilibrium Matching

Equilibrium Matching (`EquilibriumMatchingLoss`) uses the linear path but
regresses onto $c(\gamma)(x_1 - x_0)$ with an independent schedule $c$. That
is not the velocity of the path, so the divergence condition (Eq. 7) is not
enforced and the endpoint weights can be biased (Section 2.7). BTM moves the
schedule into the path itself (`SelfStoppingInterpolant`), so the target is
still $\dot I_s$ and the drift still vanishes on the data.

| | EqM | BTM |
|---|---|---|
| Regression target | $c(\gamma)(x_1 - x_0)$ | $\dot I_s$ (true path velocity) |
| Field vanishes on data | yes, by the schedule | with a self-stopping path |
| Endpoint weights | can be biased | correct at population level |
| Sampler | `EquilibriumSolver` (gradient ascent) | `AutonomousFlowSolver`, `EndpointMapSolver` |

The [example](../examples.md#10-sampling-beckmann-transport-models) trains
both on a 5-atom target with weights $(0.30, 0.30, 0.15, 0.15, 0.10)$. With
$c(\gamma) = (1-\gamma)^{0.8}$, EqM inflates the two largest atoms and shrinks
the smallest, while the BTM flow and map stay close to the target weights.

## What is and is not guaranteed

- **Theory.** Exact endpoint transport (Proposition 1) is a population result
  under regularity assumptions and a target of codimension at least two for
  the FM construction. Theorem 3 says the stop-gradient update **vanishes at
  the true map**; it says nothing about uniqueness of that fixed point or
  convergence of training. The FM current need not minimise the classical
  Beckmann transport cost.
- **Practice.** Finite networks, finite data, and finite step budgets inherit
  none of these guarantees. The paper's reported numbers (2D mass-allocation
  MAE 0.005 vs 0.102 for EqM; ImageNet 256 FID 1.87 vs 1.90 for BTM vs EqM;
  17.58 for the unguided one-step map) are empirical results under its setups.
- **Not included.** The ImageNet map experiments add adaptive loss weighting,
  gradient balancing, and a noisy boundary anchor (Appendix J.2). These are
  stabilisation heuristics outside Theorem 3 and are not part of
  `BeckmannMapLoss`; the anchor in particular can bias the terminal map.

## Reproduce

```bash
pip install -e ".[dev]"
python examples/10-sampling/03-beckmann-transport/main.py
```
