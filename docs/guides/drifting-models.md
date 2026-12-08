# Drifting Models

Drifting Models train a **one-step generator** $x = f_\theta(\epsilon)$ whose
pushforward $q_\theta = f_{\theta\sharp} p_\text{prior}$ evolves toward the data
during training, rather than at inference time. A kernel **drifting field**
$V_{p,q}(x)$ says where each generated sample should move, and it vanishes
when $q = p$. This page follows M. Deng, H. Li, T. Li, Y. Du and K. He,
*Generative Modeling via Drifting* (2026),
[arXiv:2602.04770](https://arxiv.org/abs/2602.04770).

| Piece | DeltaFlow component |
|---|---|
| Mini-batch drifting field (Alg. 2) | `drifting_field` |
| Stop-gradient drift regression (Eq. 6), feature space, normalisation, guidance | `DriftingLoss` |
| One-step sampling | `generator(noise, **cond)` or `EndpointMapSolver(generator).sample(noise)` |

There is no interpolant, no time variable, and no coupling.

## The drifting field

Given data $p$ and generated samples $q$, the field attracts toward positives
$y^+ \sim p$ and repels from negatives $y^- \sim q$ (Eq. 8 to 11),

$$
V_{p,q}(x) = \frac{1}{Z_p Z_q}\,
  \mathbb{E}_{y^+ \sim p,\, y^- \sim q}\bigl[k(x,y^+)\,k(x,y^-)\,(y^+ - y^-)\bigr],
\qquad k(x,y) = \exp\!\bigl(-\|x-y\|/\tau\bigr).
$$

Swapping $p$ and $q$ flips the sign, so $V_{p,q} = -V_{q,p}$ and $V_{p,p} = 0$.
`drifting_field` is the batched estimator of Alg. 2. The kernel logits are
normalised by two softmaxes (over the $y$ axis and over the $x$ axis),
combined by a geometric mean, then cross-weighted.

```python
from deltaflow.losses import drifting_field

v = drifting_field(x, y_pos, y_neg, temperature=0.5)   # (*, N, D)
```

`log_weight` adds per-pair log-weights to the logits. `-inf` removes a pair
(a generated sample must not be its own negative) and $\log w$ reweights one.

## The loss

Each generated sample regresses onto its own drifted, frozen copy (Eq. 6),

$$
\mathcal{L} = \mathbb{E}_\epsilon\bigl\|f_\theta(\epsilon) -
  \mathrm{sg}\bigl(f_\theta(\epsilon) + V_{p,q_\theta}(f_\theta(\epsilon))\bigr)\bigr\|^2 .
$$

The value equals $\mathbb{E}\|V\|^2$, but no gradient flows through $V$
(which depends on $\theta$ through $q_\theta$). The optimiser step moves each
$x$ toward $x + V$.

```python
from deltaflow.losses import DriftingLoss
from deltaflow.solvers import EndpointMapSolver

loss_fn = DriftingLoss()                      # tau in (0.02, 0.05, 0.2), normalised
loss = loss_fn(generator, x1)                 # generator(noise, **cond) -> x
loss.backward()

x = EndpointMapSolver(generator).sample(torch.randn(n, 2))   # one NFE
```

`DriftingLoss` draws `noise` of shape `(N, *x1.shape[1:])` by default. Pass
`noise=` yourself, or `noise_shape=` when the generator input differs from the
data shape. The generated batch is its own negative set, with the self-pair
excluded.

### Normalisation

With `normalize=True` (Appendix A.6) each feature is scaled by a
stop-gradient factor so the mean pairwise distance is $\sqrt{C}$, the
temperature becomes $\tau\sqrt{C}$, and each per-temperature drift is
rescaled to unit RMS per channel before the drifts are summed. This makes the
default temperatures work across scales. The flip side is that the
normalised loss **stays near a constant** during training. Monitor samples,
or an unnormalised `DriftingLoss(normalize=False, temperatures=...)` under
`torch.no_grad()`, instead.

### Feature space

High-dimensional data needs a feature space where the kernel is not flat.
`feature_fn(x)` returns a tensor or a dict of tensors, and the loss is
applied to each feature with $\phi(y^\pm)$ as positives and negatives, then
summed (Eq. 13, 14). A `(N, C)` tensor is one feature. A `(N, C, H, W)` map
gives one feature per location, sharing one normalisation scale (Appendix
A.5). `include_raw=True` also keeps the loss on the raw output.

```python
encoder.requires_grad_(False)                 # pretrained, frozen
loss_fn = DriftingLoss(feature_fn=lambda x: {"stage3": encoder(x)})
terms = loss_fn.loss_terms(generator, x1)    # {"loss", "raw", "stage3"}
```

Gradients flow through `feature_fn` to the generator. Freeze the encoder's
parameters yourself.

### Classes and guidance

With `group_key="y"`, `cond["y"]` labels both the generated samples (it is
forwarded to the generator) and the rows of `x1`, and the drift is computed
within each class, as running Alg. 1 once per label.

Guidance (Eq. 15, 16 and Appendix A.7) adds real samples of any class as
extra negatives with mixing rate $\gamma \in [0, 1)$,

$$
\tilde q = (1-\gamma)\,q_\theta(\cdot|c) + \gamma\,p(\cdot|\varnothing),
\qquad
q_\theta(\cdot|c) = \alpha\,p(\cdot|c) - (\alpha-1)\,p(\cdot|\varnothing)
\ \text{at equilibrium},\ \alpha = \tfrac{1}{1-\gamma}.
$$

```python
loss_fn = DriftingLoss(group_key="y")
loss = loss_fn(generator, x1, y=labels, unconditional=x_any, guidance=0.5)
```

Guidance is applied at training time only, so sampling is still one call. A
per-sample `guidance` tensor lets you train one generator conditioned on
$\alpha$.

## What is and is not guaranteed

- **Theory.** Anti-symmetry gives $q = p \Rightarrow V = 0$ for any kernel.
  The converse ($V = 0 \Rightarrow q = p$) is proved only in special cases,
  for a Gaussian kernel or for Gaussian $p, q$ under the Laplacian kernel
  (Appendix D.1). A small drift is therefore not a certificate that
  $q = p$, and there is no convergence proof for the training dynamics.
- **Estimation.** The mini-batch field, the softmax normalisation, and the
  per-batch scale factors are biased estimates of the population quantities.
  Larger positive and negative sets help (Table 2 of the paper).
- **Practice.** The reported ImageNet 256 results (1-NFE FID 1.54 in latent
  space, 1.61 in pixel space) use a pretrained feature encoder, and the
  authors report they could not make the method work on ImageNet without
  one. Breaking anti-symmetry (for example $1.5V^+ - V^-$) degrades FID from
  8.46 to above 40 in their ablation (Table 1). These are empirical results
  under the paper's setup.

## Comparison with the Beckmann endpoint map

Both `DriftingLoss` and `BeckmannMapLoss` train a network for one-step
generation with a stop-gradient regression target, and both sample with
`EndpointMapSolver`. They differ in what defines the target.

| | `BeckmannMapLoss` | `DriftingLoss` |
|---|---|---|
| Network input | point $I_s$ on a noise-to-data path | noise $\epsilon$ |
| Target | $\mathrm{sg}(T + DT\,\dot I_s)$, a JVP along the path | $\mathrm{sg}(x + V_{p,q}(x))$, a kernel field between batches |
| Needs | interpolant, coupling, JVP | positives and generated negatives, optional encoder |
| Fixed point | the exact endpoint map (Theorem 3) | any $q$ with $V_{p,q} = 0$, including $q = p$ |

## Reproduce

```bash
pip install -e ".[dev]"
python examples/20-training/05-drifting-model/main.py
```

The [example](../examples.md#20-training-drifting-models) trains a collapsed
generator on a 5-mode target with weights $(0.30, 0.30, 0.15, 0.15, 0.10)$,
then a class-conditional generator with and without guidance.
