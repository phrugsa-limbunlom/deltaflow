# Examples

The repository ships a runnable, tiered curriculum under
[`examples/`](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples).
Each example runs standalone in well under a minute on CPU, so the source can be
read, run, and modified in one sitting.

| Tier | Focus |
|---|---|
| `00-foundations/` | Core primitives in isolation (the linear interpolant) |
| `10-sampling/` | ODE sampling from a learned field (Euler flow, Beckmann transport) |
| `20-training/` | Flow-matching, delta-alignment, active flow expansion, and drifting model training runs |
| `30-inverse/` | Posterior sampling for inverse problems |
| `90-showcase/` | End-to-end demos and visualizations |

Run any of them the same way (from the repository root).

```bash
pip install -e ".[dev]"
python examples/00-foundations/01-linear-interpolant/main.py
```

---

## 00 foundations, the linear interpolant

[`examples/00-foundations/01-linear-interpolant/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/00-foundations/01-linear-interpolant/main.py)

The interpolant is the smallest primitive in the whole library. It defines the
probability path (how a noise sample and a data sample are blended at each time
`t`) and, crucially, the target velocity the model is trained to predict. This
example builds a `LinearInterpolant`, walks `t` from 0 to 1, and prints the
intermediate point and its target velocity.

```python
from deltaflow.interpolants import LinearInterpolant

interpolant = LinearInterpolant()
x1 = torch.randn(4, 2)   # data  (t=1)
x0 = torch.randn(4, 2)   # noise (t=0)

x_t, u_t = interpolant.interpolate(x1, t=torch.full((4,), 0.5), x0=x0)
```

What to notice.

- The path is the straight line $x_t = (1-t)\,x_0 + t\,x_1$, so the target
  velocity is the constant displacement $u_t = x_1 - x_0$. This is the
  **delta** the whole library is named after, the change that carries one
  distribution onto the other.
- The boundary conditions are exact. At `t=0` the point equals `x0`, at `t=1` it
  equals `x1`. The example asserts both, which is the sanity check every new
  interpolant must pass.

Run it first. Every later tier builds on this picture.

---

## 10 sampling, Euler flow

[`examples/10-sampling/01-euler-flow/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/10-sampling/01-euler-flow/main.py)

This is the shortest end-to-end story. Fit a tiny MLP velocity field on a
two-Gaussian target with flow matching, then integrate it with `EulerSolver`
(a thin Euler wrapper) to draw fresh samples.

```python
field = MLPVelocityField(dim=2)
loss_fn = ConditionalFlowMatchingLoss()
opt = torch.optim.Adam(field.parameters(), lr=2e-3)

for step in range(500):
    x1 = two_gaussians(256)
    loss = loss_fn(field, x1)         # samples x0, t internally
    opt.zero_grad(); loss.backward(); opt.step()

samples = EulerSolver(field).sample(torch.randn(1000, 2), n_steps=50)
```

What to notice.

- Training never runs the sampler. The loss draws its own `x0` and `t`, so the
  loop is ordinary regression. Sampling is a separate, later step.
- `EulerSolver.sample` integrates $dx/dt = v_\theta(x, t)$ with `n_steps`
  Euler updates. Fewer steps trade accuracy for speed, and straighter paths
  (see OT coupling) allow fewer steps.
- The printed sample mean and std should land near the target's, a quick
  numerical check that the field learned the right transport.

---

## 10 sampling, Beckmann transport models

[`examples/10-sampling/03-beckmann-transport/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/10-sampling/03-beckmann-transport/main.py)

Samples a 5-atom 2D target with weights $(0.30, 0.30, 0.15, 0.15, 0.10)$
three ways, following
[arXiv:2608.01692](https://arxiv.org/abs/2608.01692) (see the
[Beckmann Transport Models](guides/beckmann-transport.md) guide).

```python
path = SelfStoppingInterpolant(breakpoint=0.5)

# autonomous flow: plain time-blind FM, then follow b(x) until |b| is small
b = TimeBlindVelocityField(mlp())
fit(b, TimeUnconditionedFlowMatchingLoss(interpolant=path), steps=3000)
x, info = AutonomousFlowSolver(b, dt=0.05, method="heun").sample(
    x0, n_steps=300, stop_tol=0.05, return_info=True)

# direct endpoint map: stop-gradient JVP target + boundary penalty
fit(T, BeckmannMapLoss(interpolant=path, boundary_weight=1.0), steps=3000)
x_1nfe = EndpointMapSolver(T).sample(x0)
x_3nfe = EndpointMapSolver(T).sample(x0, n_iters=3)
```

What to notice.

- The printed mass per atom. An EqM baseline with the paper's schedule
  $c(\gamma) = (1-\gamma)^{0.8}$ inflates the large atoms and shrinks the
  smallest one, while the BTM flow and map stay closer to the target weights.
- `info.stopped` and `info.n_evals`. The self-stopping path makes the drift
  vanish at the atoms, so the RMS threshold freezes samples well inside the
  step budget.
- One map evaluation lands near the atoms; three iterations tighten the
  clusters. That is an empirical effect for this run, not a guarantee.

---

## 20 training, flow matching in isolation

[`examples/20-training/01-flow-matching/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/20-training/01-flow-matching/main.py)

The same objective as tier 10, stripped down to just the training loop on an
anisotropic Gaussian. Use it as the reference for the loss signature and the
`loss_type` option.

```python
loss_fn = ConditionalFlowMatchingLoss(loss_type="l2")
data = torch.randn(2000, 2) * torch.tensor([3.0, 1.0])

for step in range(300):
    x1 = data[torch.randint(len(data), (128,))]
    loss = loss_fn(field, x1)
    opt.zero_grad(); loss.backward(); opt.step()
```

See [Flow Matching](guides/flow-matching.md) for the full objective and the
interpolant options.

---

## 20 training, delta alignment

[`examples/20-training/02-delta-alignment/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/20-training/02-delta-alignment/main.py)

Delta alignment is the representation-learning half of the library. This example
fits `DeltaAlignmentLoss` on synthetic multi-level feature maps, which shows
the API without wiring a full conditional backbone.

```python
feature_dims = {"enc_1_4": 32, "enc_1_8": 64, "bottleneck": 128, "dec_1_8": 64}
projector = MultiScaleProjector(feature_dims, hidden_dim=64, out_dim=32)
loss_fn = DeltaAlignmentLoss(projector, lambda_flow=1.0, lambda_align=5.0)

total, loss_dict = loss_fn(
    v_c1, v_u1, target_v1,      # view 1: cond / uncond velocities + FM target
    v_c2, v_u2, target_v2,      # view 2
    feats_u1, feats_c1,         # view 1: per-level uncond / cond feature dicts
    feats_u2, feats_c2,         # view 2
)
```

What to notice.

- Two augmented views feed the loss. Each view carries a conditional and an
  unconditional feature dict at every hierarchy level.
- The loss aligns the **guidance-difference feature** $\Delta h = h_\text{cond}
  - h_\text{uncond}$ across the two views, not the raw features. The returned
  `loss_dict` breaks out each term for logging.

See [Delta Alignment](guides/delta-alignment.md) for the reasoning behind the
difference feature.

---

## 20 training, conditional generation with a DiT

[`examples/20-training/03-conditional-dit/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/20-training/03-conditional-dit/main.py)

The native transformer path. A small `DiT` velocity field conditions on a class
label through **adaLN-Zero** (Peebles & Xie, 2023), the shared ``time + class``
embedding drives per-block ``(shift, scale, gate)`` modulation, and the gates
start at zero so the field begins as the identity. Two toy classes (bright-top
versus bright-bottom 8x8 images) are learned with conditional flow matching, then
sampled per class with classifier-free guidance.

```python
from deltaflow.models import DiT

field = DiT(input_size=8, patch_size=2, in_channels=1, hidden_size=64,
            depth=2, num_heads=4, num_classes=2, class_dropout_prob=0.1)

loss = ConditionalFlowMatchingLoss()(field, x1, y=y)   # label rides the opaque **cond channel

# guided sampling: extrapolate between the conditional and null-token velocity
v = field.forward_with_cfg(x, t, y=torch.zeros(64, dtype=torch.long), cfg_scale=2.0)
```

What to notice.

- The label enters through the same opaque ``**cond`` channel every DeltaFlow
  loss and solver forwards unchanged, here as ``y``. No loss or solver needs to
  know about classes.
- `LabelEmbedding` carries a learned **null** token. Train-time label dropout
  teaches one network both the conditional and unconditional velocity, which is
  exactly what `DiT.forward_with_cfg` extrapolates between at sample time.
- The printed per-class pixel means separate cleanly (class 0 bright on top,
  class 1 bright on bottom), confirming the conditioning took effect.

For a tensor-by-tensor trace of this model (patchify, conditioning, adaLN-Zero
modulation, attention maps, unpatchify, CFG), see the
[DiT Walkthrough](concepts/dit.md).

---

## 20 training, active flow expansion

[`examples/20-training/04-active-flow-expansion/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/20-training/04-active-flow-expansion/main.py)

A toy version of the 2D experiment in ActFlow (De Santi et al., 2026). The
valid design space is an annulus, but the pre-training data covers only a
60 degree arc of it, so the pre-trained flow can generate only that arc.
`ActFlow` fine-tunes it on self-generated samples labelled by a black-box
verifier, steering each batch toward the uncertain frontier of what the model
already reaches. The same loop with the tilt turned off (`beta=math.inf`) is
the self-training baseline.

```python
act = ActFlow(
    field, verifier, torch.optim.Adam(field.parameters(), lr=1e-3),
    sample_shape=(2,),
    representation=FlowRepresentation(field, s=0.9, layer="net.3"),
    uncertainty=KernelUncertainty(kernel="linear", reg=1e-2),
    loss=SignedReplayFlowMatchingLoss(alpha=0.05, alpha_mode="grad_norm"),
    beta=0.1, guidance_scale=1.0,
)
act.run(n_rounds=20, n_samples=128)
```

What to notice.

- Self-training stays on the arc (coverage around 0.18). It only reinforces
  what the model already generates.
- ActFlow spreads around the ring (coverage around 0.86) while validity stays
  near 0.77. The acceptance rate drops to about 0.5 because the tilt
  deliberately queries the frontier, and the rejections become the repulsive
  term of the signed replay loss.
- The tilt is just a `Likelihood`. `PosteriorSolver` samples it with the same
  code path it uses for inverse problems.

See [Active Flow Expansion](guides/active-flow-expansion.md) for the algorithm.

---

## 20 training, drifting models

[`examples/20-training/05-drifting-model/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/20-training/05-drifting-model/main.py)

Trains a one-step generator on a 5-mode 2D target with weights
$(0.30, 0.30, 0.15, 0.15, 0.10)$, following
[arXiv:2602.04770](https://arxiv.org/abs/2602.04770) (see the
[Drifting Models](guides/drifting-models.md) guide). The generator starts
collapsed at the origin. A second run adds class labels and guidance.

```python
gen = mlp(2)                                   # noise -> sample
loss = DriftingLoss()(gen, x1)                 # mse(x, sg(x + V))
x = EndpointMapSolver(gen).sample(torch.randn(4000, 2))   # one NFE

# per-class drift, real samples of any class as guidance negatives
loss_fn = DriftingLoss(group_key="y")
loss = loss_fn(cond_gen, x1, y=labels, unconditional=x_any, guidance=0.5)
```

What to notice.

- The printed mass per mode tracks the target weights and the median distance
  to the nearest mode approaches the data's. Repulsion from the other
  generated samples spreads the collapsed start over all modes.
- The normalised training loss does not decrease, because each drift is
  rescaled to unit RMS. The `raw drift` column (an unnormalised loss under
  `torch.no_grad()`) is the one to watch.
- With guidance ($\gamma = 0.5$, $\alpha = 2$) each class sits slightly
  tighter around its own mode. The modes are well separated here, so the
  effect is small.

---

## 30 inverse, posterior sampling

[`examples/30-inverse/01-posterior/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/30-inverse/01-posterior/main.py)

The richest example. It trains a toy velocity field on synthetic Gaussian-blob
images, samples unconditionally with `EulerSolver`, then reconstructs a
centre-masked image with `PosteriorSolver`. It does this twice, once with OT
coupling and once with independent coupling, mirroring the ablation that
justifies OT as a default.

```python
base = EulerSolver(model)
operator = MaskOperator(mask)
likelihood = GaussianLikelihood(y=y, operator=operator, sigma=1.0)

solver = PosteriorSolver(
    base_solver=base,
    likelihood=likelihood,
    tweedie=LinearTweedie(),
    guidance_scale=0.5,
    grad_normalize=True,
)
recon = solver.sample(torch.randn(n, 1, 16, 16), n_steps=50)
```

What to notice.

- `PosteriorSolver` wraps the *same* Euler solver used for unconditional
  sampling. It injects a measurement-likelihood gradient per step rather than
  re-implementing integration.
- The reported observed-region MSE compares the two coupling strategies
  on the reconstruction task.
- The point is API wiring, not image quality. The dataset is synthetic and the
  backbone is deliberately tiny.

See [Inverse Problems](guides/inverse-problems.md) for the Tweedie step and the
measurement operators.

---

## 90 showcase, sampling-flow visualization

[`examples/90-showcase/02-sampling-flow-viz/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/90-showcase/02-sampling-flow-viz/main.py)
trains a small MLP velocity field on a 2D *two-moons* target, records every
intermediate sampling state, and produces four artifacts.

**Source to target evolution.** Noise (`t=0`) reshaped into the data manifold
(`t=1`). The faint neutral cloud is the target reference.

![Sampling snapshots](assets/sampling-flow/snapshots.png)

**Animated sampling.** The full Euler integration of the learned flow.

![Animated sampling flow](assets/sampling-flow/flow.gif)

**Particle trajectories.** Individual paths from noise (deep teal, `t=0`) to
data (teal, `t=1`), traced by green streamlines.

![Particle trajectories](assets/sampling-flow/trajectories.png)

**Learned velocity field.** Quiver plots of $v(x, t)$ at three times.

![Velocity field](assets/sampling-flow/velocity_field.png)

Early on the field points broadly inward. By $t \approx 0.9$ it resolves the
two-moons structure.

### Reproduce

```bash
pip install -e ".[dev]" matplotlib
python examples/90-showcase/02-sampling-flow-viz/main.py
# artifacts are written to outputs/sampling_flow_viz/
```

## 90 showcase, mini-batch OT coupling

[`examples/90-showcase/03-minibatch-ot-viz/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/90-showcase/03-minibatch-ot-viz/main.py)
contrasts two ways of pairing a source batch with a target batch before the
flow-matching regression. The independent coupling pairs sample `i` with sample
`i`, which scatters long crossing displacements across the batch. The mini-batch
OT coupling solves a small assignment problem (squared-L2 cost) and reorders the
target so each pair travels the shortest compatible distance.

**Why it matters.** Straighter pairings give the velocity field a smoother
regression target, so trajectories bend less and few-step sampling stays
accurate. The reported mean transport cost drops from the independent pairing to
the OT pairing on the same points.

![Mini-batch OT coupling](assets/minibatch-ot/minibatch_ot.png)

The source points are teal, the target points are purple. Notice how the tangle
of crossings on the left collapses into a near-parallel bundle on the right.

**Animated transport.** Both couplings carry the source cloud onto the same
target. The OT bundle stays orderly while the independent pairing sweeps long
crossing paths.

![Animated mini-batch OT transport](assets/minibatch-ot/minibatch_ot.gif)

### Reproduce

```bash
pip install -e ".[dev]" matplotlib
python examples/90-showcase/03-minibatch-ot-viz/main.py
# artifacts are written to outputs/minibatch_ot_viz/
```

## 90 showcase, inverse posterior sampling

[`examples/90-showcase/04-inverse-posterior-viz/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/90-showcase/04-inverse-posterior-viz/main.py)
trains an unconditional flow on a small image family, then reconstructs a
centre-masked measurement without any retraining. The `PosteriorSolver` steers
the same learned flow with a measurement-likelihood gradient, so the known
pixels stay fixed while the masked region is filled from the prior.

**Why it matters.** This is the inverse-problem workflow the library targets.
One generative model, trained once, adapts to different measurement operators at
sampling time. Here the operator is a binary centre mask, and the reconstruction
is the mean over sixteen posterior samples.

![Inverse posterior reconstruction](assets/inverse-posterior/inverse_posterior.png)

From left to right, the panels show the ground truth, the masked measurement,
the posterior mean reconstruction, and the absolute error. The error
concentrates inside the masked square, which is expected because the observed
region is anchored by the likelihood.

**Animated reconstruction.** The posterior mean starts as noise and settles into
the reconstruction as the solver walks from `t=0` to `t=1`, guided at every step
by the measurement likelihood.

![Animated posterior reconstruction](assets/inverse-posterior/inverse_posterior.gif)

### Reproduce

```bash
pip install -e ".[dev]" matplotlib
python examples/90-showcase/04-inverse-posterior-viz/main.py
# artifacts are written to outputs/inverse_posterior_viz/
```

## 90 showcase, Schrödinger bridge

[`examples/90-showcase/05-schrodinger-bridge-viz/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/90-showcase/05-schrodinger-bridge-viz/main.py)
first visualises the `SchrodingerBridgeInterpolant` path itself - the same
`(x0, x1)` pair sampled repeatedly at increasing diffusivity `sigma` - then
trains a velocity field against it (paired with `OTCoupling`) on a two-moons
target and inspects the resulting sampler.

**Why it matters.** It is easy to conflate the stochastic *training-time*
bridge with the *learned* sampler. Training regresses onto the conditional
velocity of a noisy Brownian bridge, but generation integrates the resulting
(deterministic) probability-flow ODE, exactly like the other flow-matching
demos.

![Schrödinger-bridge conditional paths](assets/schrodinger-bridge/bridge_paths.gif)

At `sigma=0` the bridge collapses onto the straight line (`LinearInterpolant`
exactly). Larger `sigma` widens the stochastic corridor the model must learn
to regress against, without changing the deterministic ODE it produces.

![Schrödinger-bridge trained sampler snapshots](assets/schrodinger-bridge/sb_snapshots.png)

![Learned probability-flow ODE trajectories, deterministic sampler](assets/schrodinger-bridge/sb_trajectories.png)

**Animated sampling.** The learned field integrates noise onto the two-moons
target from `t=0` to `t=1`, same as the flow-matching showcase, but the
underlying field was trained on the bridge path above.

![Animated Schrödinger-bridge sampling](assets/schrodinger-bridge/sb_flow.gif)

### Reproduce

```bash
pip install -e ".[dev]" matplotlib
python examples/90-showcase/05-schrodinger-bridge-viz/main.py
# artifacts are written to outputs/schrodinger_bridge_viz/
```

## 90 showcase, comparing all four paths

[`examples/90-showcase/06-algorithm-comparison/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/90-showcase/06-algorithm-comparison/main.py)
trains the same MLP velocity field, for the same number of steps, on the same
two-moons target, under four interpolant/coupling configurations, namely Linear with
independent coupling, Linear with `OTCoupling`, `VariancePreservingInterpolant`,
and `SchrodingerBridgeInterpolant` with `OTCoupling`.

**Why it matters.** Every DeltaFlow algorithm is a configuration of one
training loop, and this demo makes the practical differences between
configurations visible side by side, on identical data and compute budget.

**Animated sampling, side by side.** All four samplers integrate the same
noise batch over the same number of steps, so the only variable on screen is
the training configuration.

![Animated comparison of all four configurations sampling](assets/algorithm-comparison/comparison.gif)

![Final samples under each configuration](assets/algorithm-comparison/comparison.png)

![Sampled trajectories under each configuration](assets/algorithm-comparison/trajectories_comparison.png)

OT coupling produces visibly straighter trajectories than independent
coupling, which is the point of minimising batch transport cost before
regressing (see the `03-minibatch-ot-viz` showcase above for why).

### Reproduce

```bash
pip install -e ".[dev]" matplotlib
python examples/90-showcase/06-algorithm-comparison/main.py
# artifacts are written to outputs/algorithm_comparison/
```

## 90 showcase, landmark detection as conditional flow

[`examples/90-showcase/07-landmark-detection/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/90-showcase/07-landmark-detection/main.py)
frames anatomical landmark detection as a conditional flow-matching problem,
namely `p(landmarks | image)`. The velocity field transports noise onto the
stacked landmark coordinates while conditioning on the X-ray image, so sampling
at inference time *is* detection.

**Why it matters.** It shows the discriminative use of a flow model, the image
is the condition and the landmark coordinates are the generative target. This
is the downstream counterpart to the representation-learning pretraining below.

The example runs on synthetic data by default and on the real ISBI2015
cephalometric set when pointed at it (both the per-image `.txt` layout and the
Kaggle wide-CSV layout are auto-detected). It reports held-out flow-matching
loss alongside mean pixel error.

![Landmark detection on held-out cephalometric X-rays](assets/landmark-detection/landmark_detection.png)

For each test image the model draws many samples from `p(landmarks | image)`.
The orange crosses are ground truth, the teal dots are posterior samples, and
the teal plus marks are the per-landmark predicted mean. Tight sample clouds
mean confident detections, wider spreads flag genuine positional uncertainty.

### Reproduce

```bash
pip install -e ".[dev]" matplotlib
# synthetic default
python examples/90-showcase/07-landmark-detection/main.py
# real data (Kaggle ISBI2015 CSV layout)
python examples/90-showcase/07-landmark-detection/main.py \
    --data-root data/cephalometric/cepha400/cepha400 \
    --landmarks-root data/cephalometric/train_senior.csv \
    --test-landmarks-root data/cephalometric/test1_senior.csv \
    --n-landmarks 19 --image-size 64
# artifacts are written to outputs/landmark_detection/
```

## 90 showcase, guidance-aligned representation pretraining

[`examples/90-showcase/08-guidance-alignment-pretraining/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/90-showcase/08-guidance-alignment-pretraining/main.py)
is the representation-learning half of the story, the CDPM-Align pretraining
phase at toy scale. A small conditional UNet velocity field learns
`p(image | y)`, where `y` is a dataset/class label (not a landmark), with a
learned null class for classifier-free guidance. At every hierarchy level the
guidance difference `delta_h = h_cond - h_uncond` is projected by a
`MultiScaleProjector` and aligned across two noise-level views with
`DeltaAlignmentLoss` (the "Delta" in DeltaFlow).

**Why it matters.** It answers "condition on the image or on the landmark?".
Pretraining conditions on the image and generates the image, landmarks are
never used here. The claim is that guided generative pretraining yields an
anatomy-discriminative representation. We check this by freezing the backbone
and fitting a linear probe on its features, comparing against a random-init
backbone.

On the synthetic four-dataset task the probe reaches near-perfect accuracy on
held-out images (chance is 0.25) while the random-init baseline sits far lower,
and a PCA of the frozen features separates cleanly by dataset. The alignment
term is a light consistency regularizer on `delta_h` and stays small on this
easy task, its role grows on harder heterogeneous data.

![PCA of frozen pretrained-backbone features, coloured by dataset](assets/guidance-alignment/features.png)

Each dot is a held-out image placed by its frozen bottleneck feature, reduced
to 2D with PCA. Tight, well-separated colours mean the representation encodes
dataset/anatomy identity, which is why the linear probe is trivially accurate.
A random-init backbone would show the colours largely mixed.

### Reproduce

```bash
pip install -e ".[dev]" matplotlib
python examples/90-showcase/08-guidance-alignment-pretraining/main.py
# artifacts are written to outputs/guidance_alignment_pretraining/
```

## 90 showcase, Equilibrium Matching landscape and sampling

[`examples/90-showcase/09-equilibrium-matching-viz/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/90-showcase/09-equilibrium-matching-viz/main.py)
trains a noise-unconditional field with `EquilibriumMatchingLoss` on the same
2D *two-moons* target as the flow-matching showcase above, then samples it by
gradient descent on the learned landscape (no ODE integration). Reusing the
dataset makes the contrast with flow matching direct. Equilibrium Matching
drops the time-conditional dynamics of flow models, so the field $f(x)$ is
time-invariant and a single picture of it describes the whole sampler. The
interpolation coefficient $\gamma$ is implicit and never seen by the model.

**Time-invariant landscape.** Arrows are the field $f(x)$, the heatmap is the
gradient norm $|f(x)|$. The norm collapses toward zero along the two moons, so
those points are the equilibria (minima) of the implicit energy the field
descends. One panel replaces the per-time quiver the flow-matching showcase
needs.

![EqM energy landscape](assets/equilibrium-matching/energy_landscape.png)

**Gradient-descent sampling.** Pure noise settles onto the two moons as the
optimisation-based sampler iterates. Compare the final panel with the
flow-matching snapshots above, both recover the same target by very different
mechanics (gradient descent on a static landscape versus ODE integration of a
time-varying velocity).

![Gradient-descent snapshots](assets/equilibrium-matching/gd_snapshots.png)

**Animated sampling.** The full gradient-descent run.

![Animated EqM sampling](assets/equilibrium-matching/eqm_sampling.gif)

**Particle trajectories.** Individual paths from noise (deep teal) to the
samples (teal), traced by green streamlines.

![EqM sampling trajectories](assets/equilibrium-matching/gd_trajectories.png)

### Reproduce

```bash
pip install -e ".[dev]" matplotlib
python examples/90-showcase/09-equilibrium-matching-viz/main.py
# artifacts are written to outputs/equilibrium_matching_viz/
```

## 90 showcase, DiT tensor walkthrough

[`examples/90-showcase/10-dit-tensor-viz/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/90-showcase/10-dit-tensor-viz/main.py)
trains a three-channel RGB variant of the 8x8 conditional `DiT` toy, then replays
its forward pass step by step and checks the replay against `field(x, t, y)`.
It shows the image path (patches to tokens), the conditioning path (time and
label summed into one vector `c`), the adaLN-Zero modulation `c` emits, the
attention maps, the way back to a velocity, and what classifier-free guidance
does from pure noise.

![DiT attention maps](assets/dit-walkthrough/attention.png)

The [DiT Walkthrough](concepts/dit.md) page hosts an interactive, guided tour
of the same forward pass. Start with the image, follow each transformer block's
attention and MLP tensors, then project and unpatchify back to a velocity image.
RGB and individual-channel views, named layer navigation, and linked patch
selection accompany the live heatmaps, followed by the full figure-by-figure
explanation.

### Reproduce

```bash
pip install -e ".[dev]" matplotlib
python examples/90-showcase/10-dit-tensor-viz/main.py
# artifacts are written to outputs/dit_tensor_viz/ (PNGs and dit_trace.json)
```

## 90 showcase, active flow expansion

[`examples/90-showcase/11-active-flow-expansion-viz/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/90-showcase/11-active-flow-expansion-viz/main.py)
replays the annulus toy from the [Active Flow Expansion](guides/active-flow-expansion.md)
guide round by round. A flow pre-trained on a 60 degree arc is fine-tuned for
20 rounds of 128 verifier queries, once by self-training (`beta=inf`) and once
by ActFlow (`beta=0.1`), from the same weights.

![Self-training against ActFlow, round by round](assets/active-flow-expansion/expansion.gif)

**Why it matters.** Self-training only re-learns the displacement toward the
arc it already reaches, so its coverage stays flat. ActFlow tilts each batch
toward high verifier uncertainty, its queries land beyond the generable set
(some are rejected, in yellow), and the accepted ones pull the flow around the
ring.

![Model samples and labelled queries per round](assets/active-flow-expansion/expansion_rounds.png)

The uncertainty $\sigma_t(\phi_s(x))$ is computed in the flow's own noised
representation, not in input space. It collapses where queries have been made,
and the bright frontier marks where the next round samples.

![Verifier uncertainty over rounds](assets/active-flow-expansion/uncertainty_rounds.png)

![Coverage and validity per round](assets/active-flow-expansion/coverage.png)

Validity dips while ActFlow explores (frontier queries are often invalid) and
recovers as the signed replay loss repels rejected samples.

### Reproduce

```bash
pip install -e ".[dev]" matplotlib
python examples/90-showcase/11-active-flow-expansion-viz/main.py
# artifacts are written to outputs/active_flow_expansion_viz/
```

## 90 showcase, time-unconditioned flow matching

[`examples/90-showcase/12-time-unconditioned-fm-viz/main.py`](https://github.com/phrugsa-limbunlom/deltaflow/blob/main/examples/90-showcase/12-time-unconditioned-fm-viz/main.py)
compares a time-conditioned velocity field $v(x, t)$
(`ConditionalFlowMatchingLoss`) with a time-blind one $v(x)$
(`TimeUnconditionedFlowMatchingLoss` + `TimeBlindVelocityField`) on two-moons,
following [arXiv:2605.08344](https://arxiv.org/abs/2605.08344).

![Training loss, conditioned vs time-blind](assets/time-unconditioned-fm/loss_curves.png)

![Samples from both models](assets/time-unconditioned-fm/samples.png)

![Sampling from noise, conditioned vs time-blind](assets/time-unconditioned-fm/samples.gif)

**Caveat.** In 2D the data fills the whole space, so time is not identifiable
from $x_t$ and the time-blind model is visibly worse. The paper's claim is
about high dimensions.

**Why it works in high dimensions.** When data lies near a $k$-dimensional
subspace of $\mathbb{R}^d$, the directions orthogonal to the data carry only
noise scaled by $(1-t)$, so $t$ can be read off a single $x_t$ with error
$O(1/\sqrt{d-k})$. The
[Time-Unconditioned Flow Matching](guides/time-unconditioned-fm.md) guide walks
through this geometry step by step.

![x_t collapsing onto the data plane](assets/time-unconditioned-fm/geometry_3d.gif)

![Time recovered from a single noisy observation](assets/time-unconditioned-fm/time_identifiability.png)

### Reproduce

```bash
pip install -e ".[dev]" matplotlib
python examples/90-showcase/12-time-unconditioned-fm-viz/main.py
# artifacts are written to outputs/time_unconditioned_fm_viz/
```