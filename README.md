<p align="center">
  <img src="https://raw.githubusercontent.com/phrugsa-limbunlom/deltaflow/main/docs/assets/logo.svg" alt="DeltaFlow logo" width="180">
</p>

<p align="center">
    <a href="https://pypi.org/project/torchdeltaflow/" target="_blank" title="PyPI version">
        <img alt="PyPI" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fpypi.org%2Fpypi%2Ftorchdeltaflow%2Fjson&query=%24.info.version&prefix=v&label=pypi&style=flat-square&color=7a5cc0&cacheSeconds=300">
    </a>
    <a href="https://github.com/phrugsa-limbunlom/deltaflow/blob/main/LICENSE" target="_blank" title="License">
        <img alt="License" src="https://img.shields.io/github/license/phrugsa-limbunlom/deltaflow?style=flat-square&color=3f9e73">
    </a>
    <a href="https://pepy.tech/project/torchdeltaflow" target="_blank" title="Downloads">
        <img alt="Downloads" src="https://static.pepy.tech/badge/torchdeltaflow?style=flat-square">
    </a>
    <a href="https://github.com/phrugsa-limbunlom/deltaflow" target="_blank" title="GitHub Repo Stars">
        <img alt="GitHub Stars" src="https://img.shields.io/github/stars/phrugsa-limbunlom/deltaflow?style=social">
    </a>
    <a href="https://deepwiki.com/phrugsa-limbunlom/deltaflow" target="_blank" title="Ask DeepWiki">
        <img alt="Ask DeepWiki" src="https://img.shields.io/badge/Ask-DeepWiki-155e63?style=flat-square">
    </a>
    <a href="https://github.com/phrugsa-limbunlom/deltaflow/actions/workflows/ci.yml" target="_blank" title="Build Status">
        <img alt="Build Status" src="https://img.shields.io/github/actions/workflow/status/phrugsa-limbunlom/deltaflow/ci.yml?branch=main&style=flat-square&label=build&color=3f9e73">
    </a>
    <a href="https://github.com/phrugsa-limbunlom/deltaflow/actions/workflows/docs.yml" target="_blank" title="Documentation">
        <img alt="Docs" src="https://img.shields.io/github/actions/workflow/status/phrugsa-limbunlom/deltaflow/docs.yml?branch=main&style=flat-square&label=docs&color=0f9bab">
    </a>
    <a href="https://pypi.org/project/torchdeltaflow/" target="_blank" title="Python Versions">
        <img alt="Python Versions" src="https://img.shields.io/pypi/pyversions/torchdeltaflow?style=flat-square&color=e0b13c">
    </a>
</p>

<h1 align="center">DeltaFlow: modular flow-based generative modelling in PyTorch</h1>
<h3 align="center">Composable PyTorch primitives for training, sampling, and repurposing generative flows, built around the displacement between two distributions.</h3>

<p align="center">
  <img src="https://raw.githubusercontent.com/phrugsa-limbunlom/deltaflow/main/docs/assets/sampling-flow/flow.gif" alt="A learned velocity field transporting noise onto a two-moons distribution" width="480"/>
  <br>
  <em>A learned field integrated from noise onto data with <code>EulerSolver</code>.</em>
</p>

## What is DeltaFlow?

DeltaFlow is a modular PyTorch library for flow-based generative modelling. It provides composable building blocks to train, sample, and repurpose continuous-time flows on any data that can be represented as a tensor: probability paths, noise-data couplings, training objectives, ODE and optimisation-based samplers, velocity-field models with classifier-free guidance, a training loop, posterior sampling for inverse problems, representation learning, and verifier-guided generative design. Swap one component without rewriting the rest of the pipeline.

The core primitives are domain-agnostic, and domain-specific code is kept at the edges (`deltaflow.datasets`, `examples/`). As a worked example, the repository includes 2D radiography pipelines (chest X-ray, cephalometric, and hand radiographs) for data-scarce generative pretraining and landmark detection.

The whole library follows from one idea, a **delta** (the change carried from a source distribution to a target one) and the **flow** that realises it.

- **Δ, the change between two distributions.** The learning signal is a displacement, $\Delta = x_1 - x_0$, the straight-line velocity that carries a source sample $x_0$ (noise) onto a data sample $x_1$. Regressing a field onto this displacement is exactly the flow-matching objective.
- **Flow, integrating the change.** A learned field $v_\theta(x, t)$ is integrated as an ODE, $dx/dt = v_\theta(x, t)$, transporting the whole source density onto the data density with a simple Euler or Heun solver.
- **Straighter Δ via optimal transport.** Which target each source pairs with is a choice. Mini-batch optimal-transport coupling solves the discrete Kantorovich assignment on each batch, so the displacements stay short and the flow stays straight, which is what lets the model sample in fewer steps.

So DeltaFlow implements each component once and lets the method be a configuration.

| Component | The question it answers | Package |
|---|---|---|
| **Velocity field** | what carries noise onto data? | `deltaflow.core`, `deltaflow.models` |
| **Interpolant** | along which path do noise and data connect? | `deltaflow.interpolants` |
| **Coupling** | which noise sample is paired with which datum? | `deltaflow.trainer` |
| **Objective** | how is the field fit to data? | `deltaflow.losses` |
| **Training loop** | how is the fit run at scale? | `deltaflow.trainer` |
| **Solver** | which dynamics turn the field into samples? | `deltaflow.solvers` |
| **Inverse** | how does one measurement steer sampling? | `deltaflow.inverse` |
| **Expansion** | how does a verifier grow what the model can generate? | `deltaflow.expansion` |

One composition gives flow matching with an independent coupling. Another gives OT-coupled rectified flow. Another gives posterior sampling for an inverse problem, reusing the very same pretrained field.

Full documentation lives on the [**DeltaFlow website**](https://phrugsa-limbunlom.github.io/deltaflow).

## What's inside

### Velocity-field models (`deltaflow.models`)

| Component | Role |
|---|---|
| `WrappedBackbone` | adapts any `nn.Module` (UNet, DiT, ...) to the velocity-field interface, normalising and rescaling `t` |
| `TimeBlindVelocityField` | wraps a network `net(x)` that never sees `t`, for time-unconditioned flow matching |
| `DiT` | Diffusion Transformer with adaLN-Zero conditioning on time and class label |
| Classifier-free guidance | `DiT` trains with label dropout to a learned null token, and `DiT.forward_with_cfg` returns $v_\text{uncond} + s\,(v_\text{cond} - v_\text{uncond})$ |
| `EMA` | exponential moving average of weights for sampling |
| `ProjectorHead`, `MultiScaleProjector` | project multi-level backbone features for `DeltaAlignmentLoss` |

### Probability paths (`deltaflow.interpolants`)

The path decides how noise becomes data. Every path returns the interpolated state $x_t$ and its conditional target velocity $u_t$.

| Interpolant | Path |
|---|---|
| `LinearInterpolant` | straight-line rectified-flow path, $x_t = (1-t)x_0 + t x_1$, $u_t = x_1 - x_0$ |
| `VariancePreservingInterpolant` | trigonometric diffusion path, $\alpha_t = \sin(\tfrac{\pi}{2}t)$, $\sigma_t = \cos(\tfrac{\pi}{2}t)$ |
| `OTInterpolant` | the linear path applied after a mini-batch OT re-ordering of $x_0$ |
| `SchrodingerBridgeInterpolant` | entropic Schrödinger-bridge path, a Brownian bridge $x_t = (1-t)x_0 + t x_1 + \sigma\sqrt{t(1-t)}\,z$ around the straight line, diffusivity $\sigma$ |
| `EquilibriumInterpolant` | the noise-to-data path for Equilibrium Matching, with a time-invariant gradient target |
| `SelfStoppingInterpolant` | straight path with a $C^1$ linear-then-quadratic clock, $\dot I_1 = 0$, so a Beckmann autonomous drift vanishes on the data |

### Couplings (`deltaflow.trainer`)

The coupling decides which noise becomes which datum. Straighter pairings mean straighter paths and fewer sampling steps.

| Coupling | Pairing |
|---|---|
| `IndependentCoupling` | draw $x_0 \sim \mathcal{N}(0, I)$ independently of $x_1$, the classical setup |
| `OTCoupling` | permute $x_0$ within the batch to minimise squared transport cost (Hungarian, greedy fallback) |

### Training loop (`deltaflow.trainer`)

`train(model, optimizer, loss_fn, loader, TrainConfig(...))` runs any DeltaFlow loss with mixed precision, gradient accumulation and clipping, EMA, periodic checkpoints, and resume (`save_checkpoint`, `load_checkpoint`). `ImageFolderStream` and `build_loader` stream image folders into batches.

### Objectives (`deltaflow.losses`)

| Objective | Idea |
|---|---|
| `ConditionalFlowMatchingLoss` | regress $v_\theta(x_t, t)$ onto the path's conditional velocity $u_t$ |
| `TimeUnconditionedFlowMatchingLoss` | time-blind flow matching, regress $v_\theta(x_t)$ with no time input; time is recoverable from $x_t$ for high-dimensional data |
| `EquilibriumMatchingLoss` | learn a time-invariant gradient field whose equilibria are the data |
| `BeckmannMapLoss` | learn the Beckmann endpoint map $T$ directly, a stop-gradient JVP target $\mathrm{sg}(T + DT\,\dot I_s)$ plus a boundary penalty $\lambda \lVert T(x_1) - x_1 \rVert^2$ |
| `DriftingLoss` | train a one-step generator $x = f_\theta(\epsilon)$ by regressing onto $\mathrm{sg}(x + V_{p,q}(x))$, a kernel drift that attracts to data and repels from generated samples and vanishes at $q = p$ |
| `DeltaAlignmentLoss` | align the guidance-difference feature $\Delta h = h_\text{cond} - h_\text{uncond}$ across two views, an anatomy-cancelling representation loss |
| `SignedReplayFlowMatchingLoss` | flow matching on verifier-accepted samples minus $\alpha_t$ times flow matching on rejected ones, accept to attract and reject to repel |

### Solvers (`deltaflow.solvers`)

| Solver | Dynamics |
|---|---|
| `EulerSolver` | first-order explicit Euler integration of the flow ODE |
| `HeunSolver` | second-order Heun integration, more accurate at low step counts |
| `EquilibriumSolver` | gradient descent (optionally with Nesterov momentum) on a learned equilibrium landscape |
| `AutonomousFlowSolver` | follow an autonomous drift $\dot X = b(X)$ toward its endpoint with a step budget and per-sample stopping |
| `EndpointMapSolver` | one-step (or iterated) generation with a learned endpoint map |
| `PosteriorSolver` | wraps any base solver and injects a measurement-likelihood gradient per step |

### Inverse problems (`deltaflow.inverse`)

Measurement operators (`MaskOperator`, `BlurOperator`, `DownsampleOperator`, `IdentityOperator`), a flow-matching Tweedie decomposition (`LinearTweedie`, `VPTweedie`) that recovers a clean-signal estimate from $(x_t, v_t, t)$, and Gaussian likelihoods (`GaussianLikelihood`) with an optional decoder pullback for the latent-space case.

### Generable-set expansion (`deltaflow.expansion`)

Active Flow Expansion (`ActFlow`) grows the set of designs a pre-trained flow can generate, not just its fit to the data. Each round it reads features $\phi_s$ from the velocity field (`FlowRepresentation`), fits a verifier-uncertainty $\sigma_t$ on them (`KernelUncertainty`), samples the tilt $p_\theta \exp(\sigma_t/\beta)$ through `PosteriorSolver` (`UncertaintyGuidance`), queries a black-box verifier, and fine-tunes with `SignedReplayFlowMatchingLoss`. `generable_coverage` measures the result.

### Datasets and utilities (`deltaflow.datasets`, `deltaflow.utils`)

`deltaflow.datasets` holds the example-domain wrappers (`ChestXrayDataset`, `CephalometricDataset`, `ISBI2015CephalometricDataset`, `HandRadiographDataset`). `deltaflow.utils` provides numerical-stability helpers (`StabilityConfig`, safe normalisation and clamping), batch OT permutation, time broadcasting, and image I/O.

## Install

```bash
pip install torchdeltaflow
# or, from source with docs and dev tooling:
pip install -e ".[dev]"
```

The import name is `deltaflow`.

## Usage

Each block below is one method, in as few lines as it takes. Annotated, full-scale versions live in the [examples gallery](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples).

### Flow matching

[Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), Lipman et al. 2023. Regress a velocity field onto the conditional velocity of a probability path. With DeltaFlow's primitives, that is the loop itself.

<p align="center">
  <img src="https://raw.githubusercontent.com/phrugsa-limbunlom/deltaflow/main/docs/assets/sampling-flow/snapshots.png" alt="Noise at t=0 reshaped into a two-moons manifold at t=1" width="760"/>
  <br>
  <em>Noise at <code>t=0</code> reshaped into the two-moons data manifold at <code>t=1</code>. The faint cloud is the target reference.</em>
</p>

```python
import torch
from deltaflow.interpolants import LinearInterpolant
from deltaflow.losses import ConditionalFlowMatchingLoss
from deltaflow.solvers import EulerSolver

loss_fn = ConditionalFlowMatchingLoss(interpolant=LinearInterpolant())
loss = loss_fn(model, x1)                        # model(x_t, t) -> predicted velocity
loss.backward()

samples = EulerSolver(model).sample(torch.randn(1000, 2), n_steps=50)
```

### Optimal-transport couplings

[Improving and generalizing flow-based generative models with minibatch optimal transport](https://arxiv.org/abs/2302.00482), Tong et al. 2024. Pair each noise sample with the right datum and the paths straighten, so generation needs fewer steps. This hard assignment is the zero-entropy limit of the static Schrödinger bridge.

<p align="center">
  <img src="https://raw.githubusercontent.com/phrugsa-limbunlom/deltaflow/main/docs/assets/minibatch-ot/minibatch_ot.gif" alt="Independent coupling with crossing paths beside a straighter OT coupling" width="760"/>
  <br>
  <em>The same source and target clouds under two couplings. The independent pairing sweeps long crossing paths, the OT pairing stays an orderly bundle at lower transport cost.</em>
</p>

```python
from deltaflow.losses import ConditionalFlowMatchingLoss
from deltaflow.trainer import OTCoupling

loss_fn = ConditionalFlowMatchingLoss(coupling=OTCoupling())   # same objective, OT pairs
loss = loss_fn(model, x1)
```

### Variance-preserving path

[SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers](https://arxiv.org/abs/2401.08740), Ma et al. 2024, building on [Stochastic Interpolants](https://arxiv.org/abs/2303.08797), Albergo et al. 2023. Swap the interpolant and the same loss and solver run a variance-preserving diffusion path instead of the straight one.

```python
from deltaflow.interpolants import VariancePreservingInterpolant
from deltaflow.losses import ConditionalFlowMatchingLoss

loss_fn = ConditionalFlowMatchingLoss(interpolant=VariancePreservingInterpolant())
loss = loss_fn(model, x1)
```

### Schrödinger bridge

[Diffusion Schrödinger Bridge with Applications to Score-Based Generative Modeling](https://arxiv.org/abs/2106.01357), De Bortoli et al. 2021; [Simulation-Free Schrödinger Bridges via Score and Flow Matching](https://arxiv.org/abs/2307.03672) (SF2M), Tong et al. 2024. The dynamic Schrödinger bridge between noise and data, conditioned on an endpoint pair, is a Brownian bridge around the straight-line path; regressing onto its conditional velocity trains a stochastic interpolant that recovers the entropic optimal-transport bridge as the coupling of `(x0, x1)` approaches the true OT plan. Pairing endpoints with `OTCoupling` (rather than drawing them independently) is what makes this approximation tight in practice.

```python
from deltaflow.interpolants import SchrodingerBridgeInterpolant
from deltaflow.losses import ConditionalFlowMatchingLoss
from deltaflow.trainer import OTCoupling

loss_fn = ConditionalFlowMatchingLoss(
    interpolant=SchrodingerBridgeInterpolant(sigma=1.0),
    coupling=OTCoupling(),
)
loss = loss_fn(model, x1)
```

![Schrödinger-bridge conditional paths](https://raw.githubusercontent.com/phrugsa-limbunlom/deltaflow/main/docs/assets/schrodinger-bridge/bridge_paths.gif)

### Comparing the paths

Every algorithm above is the *same* training loop; only the `interpolant=` (and optionally `coupling=`) argument to `ConditionalFlowMatchingLoss` changes. Training an identical MLP on a two-moons target with each configuration for the same number of steps makes the differences concrete:

| Path | `interpolant=` | `coupling=` |
|---|---|---|
| Linear (independent) | `LinearInterpolant()` | *(none, `x0 ~ N(0,I)`)* |
| OT coupling | `LinearInterpolant()` | `OTCoupling()` |
| Variance-preserving | `VariancePreservingInterpolant()` | *(none)* |
| Schrödinger bridge | `SchrodingerBridgeInterpolant(sigma=0.5)` | `OTCoupling()` |

**Side by side, animated.** All four samplers integrated from the *same* noise batch, at the *same* number of steps, so the only difference on screen is the training configuration:

![Animated comparison of all four configurations sampling](https://raw.githubusercontent.com/phrugsa-limbunlom/deltaflow/main/docs/assets/algorithm-comparison/comparison.gif)

![Final samples under each configuration](https://raw.githubusercontent.com/phrugsa-limbunlom/deltaflow/main/docs/assets/algorithm-comparison/comparison.png)

![Sampled trajectories under each configuration](https://raw.githubusercontent.com/phrugsa-limbunlom/deltaflow/main/docs/assets/algorithm-comparison/trajectories_comparison.png)

OT coupling produces the straightest source-to-target trajectories of the four (compare the crossing paths on the left to the untangled bundle in the second panel), which is the practical benefit of minimising batch transport cost before regressing. Reproduce this figure with [`examples/90-showcase/06-algorithm-comparison/`](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples/90-showcase/06-algorithm-comparison).

### Delta alignment

The same difference principle powers an optional representation-learning loss. For a conditionally-generated backbone, the guidance-difference feature $\Delta h = h_\text{cond} - h_\text{uncond}$ isolates what the conditioning changed at each hierarchy level, largely cancelling the anatomy both passes share. Aligning $\Delta h$ across two augmented views encourages a guidance representation that is consistent regardless of anatomy. The guidance difference itself follows [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598), Ho & Salimans 2022.

```python
from deltaflow.losses import DeltaAlignmentLoss
from deltaflow.models import MultiScaleProjector

projector = MultiScaleProjector(feature_dims={"enc_1_4": 256, "bottleneck": 1024})
loss_fn = DeltaAlignmentLoss(projector, lambda_flow=1.0, lambda_align=5.0)

total, loss_dict = loss_fn(
    v_c1, v_u1, target_v1,
    v_c2, v_u2, target_v2,
    feats_u1, feats_c1, feats_u2, feats_c2,
)
```

### Posterior sampling for inverse problems

[FlowDPS: Flow-Driven Posterior Sampling for Inverse Problems](https://arxiv.org/abs/2503.08136), Kim et al. 2025, and [Flower: A Flow-Matching Solver for Inverse Problems](https://arxiv.org/abs/2509.26287), Pourya et al. 2025. Reconstruct a masked or degraded measurement with a field trained once, no retraining. `PosteriorSolver` wraps the same Euler solver and injects a measurement-likelihood gradient at every step, so the base integrator is reused rather than re-implemented.

<p align="center">
  <img src="https://raw.githubusercontent.com/phrugsa-limbunlom/deltaflow/main/docs/assets/inverse-posterior/inverse_posterior.gif" alt="A posterior mean forming from noise to fill a masked image centre" width="760"/>
  <br>
  <em>The posterior mean fills a masked centre step by step. The known pixels stay anchored by the likelihood while the flow supplies the rest.</em>
</p>

```python
import torch
from deltaflow.inverse import GaussianLikelihood, LinearTweedie, MaskOperator
from deltaflow.solvers import EulerSolver, PosteriorSolver

likelihood = GaussianLikelihood(y=y, operator=MaskOperator(mask), sigma=1.0)
solver = PosteriorSolver(
    base_solver=EulerSolver(model),
    likelihood=likelihood,
    tweedie=LinearTweedie(),
    guidance_scale=0.5,
    grad_normalize=True,
)
x = solver.sample(torch.randn(16, 1, 16, 16), n_steps=60)     # posterior samples
```

### Active flow expansion

[Active Flow Expansion for Out-of-Distribution Discovery: from Theory to Molecules](https://arxiv.org/abs/2606.08802), De Santi et al. 2026. Grow a pre-trained flow's generable set toward everything a black-box verifier accepts. Each round steers self-generation toward high verifier uncertainty in the flow's own noised representation, then fine-tunes on the accepted (attract) and rejected (repel) samples. On a toy annulus whose training data covers one arc, coverage rises from 0.18 with plain self-training to 0.86 with ActFlow.

```python
import torch
from deltaflow.expansion import ActFlow, FlowRepresentation, KernelUncertainty
from deltaflow.losses import SignedReplayFlowMatchingLoss

act = ActFlow(
    model, verifier, torch.optim.Adam(model.parameters(), lr=1e-3),
    sample_shape=(2,),
    representation=FlowRepresentation(model, s=0.9, layer="net.3"),   # phi_s
    uncertainty=KernelUncertainty(kernel="linear", reg=1e-2),         # sigma_t, Eq. 10
    loss=SignedReplayFlowMatchingLoss(alpha=0.05, alpha_mode="grad_norm"),
    beta=0.1, guidance_scale=1.0,                                     # tilt p * exp(sigma / beta)
)
rounds = act.run(n_rounds=20, n_samples=128)
```

## Visualizing the algorithm

Beyond the animations above, [`examples/90-showcase/02-sampling-flow-viz/`](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples/90-showcase/02-sampling-flow-viz) records every intermediate state of a small MLP field trained on a 2D two-moons target.

<p align="center">
  <img src="https://raw.githubusercontent.com/phrugsa-limbunlom/deltaflow/main/docs/assets/sampling-flow/trajectories.png" alt="Individual particle trajectories from noise to data" width="620"/>
  <br>
  <em>Individual sample paths from noise to data, traced as streamlines.</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/phrugsa-limbunlom/deltaflow/main/docs/assets/sampling-flow/velocity_field.png" alt="Quiver plots of the learned velocity field at three times" width="620"/>
  <br>
  <em>Quiver plots of <code>v(x, t)</code> at three times, pointing broadly inward early on and resolving the two-moons structure by <code>t ≈ 0.9</code>.</em>
</p>

Reproduce every figure with:

```bash
pip install -e ".[dev]" matplotlib
python examples/90-showcase/02-sampling-flow-viz/main.py     # sampling flow figures and gif
python examples/90-showcase/03-minibatch-ot-viz/main.py      # OT vs independent coupling
python examples/90-showcase/04-inverse-posterior-viz/main.py # posterior reconstruction
python examples/90-showcase/07-landmark-detection/main.py    # landmark detection as conditional flow
python examples/90-showcase/08-guidance-alignment-pretraining/main.py # guidance-aligned pretraining
```

### Example domain: landmark detection and representation learning in 2D radiography

Two paired showcases apply the domain-agnostic primitives to anatomical landmarks. [`07-landmark-detection/`](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples/90-showcase/07-landmark-detection) frames detection as a conditional flow `p(landmarks | image)`, so sampling at inference time is detection (synthetic by default, with real ISBI2015 cephalometric support). [`08-guidance-alignment-pretraining/`](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples/90-showcase/08-guidance-alignment-pretraining) is the representation-learning counterpart, the CDPM-Align pretraining phase, where a class-conditioned image flow plus the `DeltaAlignmentLoss` over `Δh = h_cond − h_uncond` yields an anatomy-discriminative backbone.

<p align="center">
  <img src="https://raw.githubusercontent.com/phrugsa-limbunlom/deltaflow/main/docs/assets/landmark-detection/landmark_detection.png" alt="Landmark detection on held-out cephalometric X-rays" width="900"/>
  <br>
  <em>Detection as posterior sampling. Orange crosses are ground truth, teal dots are samples from <code>p(landmarks | image)</code>, and teal pluses are the predicted means. Sample spread is a built-in uncertainty estimate.</em>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/phrugsa-limbunlom/deltaflow/main/docs/assets/guidance-alignment/features.png" alt="PCA of frozen pretrained-backbone features, coloured by dataset" width="520"/>
  <br>
  <em>PCA of the frozen backbone features on held-out images. The four synthetic datasets separate cleanly, so a linear probe recovers dataset identity trivially, evidence that guided generative pretraining learned an anatomy-discriminative representation.</em>
</p>

## Examples

The [`examples/`](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples) tree is a tiered, runnable curriculum.

| Tier | Learn to |
|---|---|
| [`00-foundations/`](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples/00-foundations) | work with interpolants and the linear probability path |
| [`10-sampling/`](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples/10-sampling) | integrate a learned field with the Euler and Heun solvers, and sample Beckmann transport flows and one-step maps |
| [`20-training/`](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples/20-training) | fit a field with flow matching, OT coupling, and delta alignment, expand it with ActFlow, and train a one-step drifting generator |
| [`90-showcase/`](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples/90-showcase) | study end-to-end demos and the visualizations above, including the [Schrödinger-bridge path and trained sampler](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples/90-showcase/05-schrodinger-bridge-viz), the [four-algorithm comparison](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples/90-showcase/06-algorithm-comparison), [landmark detection as conditional flow](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples/90-showcase/07-landmark-detection), and [guidance-aligned representation pretraining](https://github.com/phrugsa-limbunlom/deltaflow/tree/main/examples/90-showcase/08-guidance-alignment-pretraining) |

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before getting started.

## Citation

If DeltaFlow is useful in published research, please cite it (see [CITATION.cff](CITATION.cff)):

```bibtex
@misc{deltaflow_library_2025,
  author = {Limbunlom, Phrugsa},
  title  = {{DeltaFlow}: Optimal-Transport Flow Matching for Data-Scarce Domains in {PyTorch}},
  year   = {2025},
  url    = {https://github.com/phrugsa-limbunlom/deltaflow},
}
```

## Citations

DeltaFlow builds on the following work.

```bibtex
@inproceedings{lipman2023flow,
  title  = {Flow Matching for Generative Modeling},
  author = {Lipman, Yaron and Chen, Ricky T. Q. and Ben-Hamu, Heli and Nickel, Maximilian and Le, Matt},
  year   = {2023},
  eprint = {2210.02747},
  url    = {https://arxiv.org/abs/2210.02747},
}
```

```bibtex
@inproceedings{liu2023flow,
  title  = {Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow},
  author = {Liu, Xingchao and Gong, Chengyue and Liu, Qiang},
  year   = {2023},
  eprint = {2209.03003},
  url    = {https://arxiv.org/abs/2209.03003},
}
```

```bibtex
@article{albergo2023stochastic,
  title  = {Stochastic Interpolants: A Unifying Framework for Flows and Diffusions},
  author = {Albergo, Michael S. and Boffi, Nicholas M. and Vanden-Eijnden, Eric},
  year   = {2023},
  eprint = {2303.08797},
  url    = {https://arxiv.org/abs/2303.08797},
}
```

```bibtex
@article{ma2024sit,
  title  = {SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers},
  author = {Ma, Nanye and Goldstein, Mark and Albergo, Michael S. and Boffi, Nicholas M. and Vanden-Eijnden, Eric and Xie, Saining},
  year   = {2024},
  eprint = {2401.08740},
  url    = {https://arxiv.org/abs/2401.08740},
}
```

```bibtex
@article{tong2024improving,
  title   = {Improving and generalizing flow-based generative models with minibatch optimal transport},
  author  = {Tong, Alexander and Fatras, Kilian and Malkin, Nikolay and Huguet, Guillaume and Zhang, Yanlei and Rector-Brooks, Jarrid and Wolf, Guy and Bengio, Yoshua},
  journal = {Transactions on Machine Learning Research},
  year    = {2024},
  eprint  = {2302.00482},
  url     = {https://arxiv.org/abs/2302.00482},
}
```

```bibtex
@inproceedings{ho2022classifier,
  title  = {Classifier-Free Diffusion Guidance},
  author = {Ho, Jonathan and Salimans, Tim},
  year   = {2022},
  eprint = {2207.12598},
  url    = {https://arxiv.org/abs/2207.12598},
}
```

```bibtex
@inproceedings{kim2025flowdps,
  title  = {FlowDPS: Flow-Driven Posterior Sampling for Inverse Problems},
  author = {Kim, Jeongsol and Kim, Bryan Sangwoo and Ye, Jong Chul},
  year   = {2025},
  eprint = {2503.08136},
  url    = {https://arxiv.org/abs/2503.08136},
}
```

```bibtex
@article{pourya2025flower,
  title  = {Flower: A Flow-Matching Solver for Inverse Problems},
  author = {Pourya, Mehrsa and El Rawas, Bassam and Unser, Michael},
  year   = {2025},
  eprint = {2509.26287},
  url    = {https://arxiv.org/abs/2509.26287},
}
```

```bibtex
@article{debortoli2021diffusion,
  title  = {Diffusion Schr{\"o}dinger Bridge with Applications to Score-Based Generative Modeling},
  author = {De Bortoli, Valentin and Thornton, James and Heng, Jeremy and Doucet, Arnaud},
  year   = {2021},
  eprint = {2106.01357},
  url    = {https://arxiv.org/abs/2106.01357},
}
```

```bibtex
@article{tong2024simulationfree,
  title   = {Simulation-Free Schr{\"o}dinger Bridges via Score and Flow Matching},
  author  = {Tong, Alexander and Malkin, Nikolay and Fatras, Kilian and Atanackovic, Lazar and Zhang, Yanlei and Huguet, Guillaume and Wolf, Guy and Bengio, Yoshua},
  year    = {2024},
  eprint  = {2307.03672},
  url     = {https://arxiv.org/abs/2307.03672},
}
```

```bibtex
@article{desanti2026actflow,
  title   = {Active Flow Expansion for Out-of-Distribution Discovery: from Theory to Molecules},
  author  = {De Santi, Riccardo and Lee, Bruce and Perez Jensen, Cristian and Protopapas, Kimon and Tang, Sophia and Liu, Cheng-Hao and Chatterjee, Pranam and Yue, Yisong and Krause, Andreas},
  year    = {2026},
  eprint  = {2606.08802},
  url     = {https://arxiv.org/abs/2606.08802},
}
```

## License

MIT. See [LICENSE](LICENSE).
