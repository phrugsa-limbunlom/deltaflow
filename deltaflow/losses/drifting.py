"""Drifting Models: one-step generators trained by a kernel drifting field."""

from typing import Any, Callable, Dict, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.base_loss import BaseLoss

FeatureFn = Callable[[torch.Tensor], Union[torch.Tensor, Dict[str, torch.Tensor]]]


def drifting_field(
    x: torch.Tensor,
    y_pos: torch.Tensor,
    y_neg: torch.Tensor,
    temperature: float,
    log_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Mini-batch drifting field \(V_{p,q}(x)\) (Alg. 2 of Deng et al., 2026).

    Attraction toward positives \(y^+ \sim p\) minus repulsion from negatives
    \(y^- \sim q\), with the Laplacian kernel \(k(x, y) = \exp(-\|x-y\|/\tau)\),

    \[
    V_{p,q}(x) = \frac{1}{Z_p Z_q}\,
        \mathbb{E}_{p,q}\bigl[k(x,y^+)\,k(x,y^-)\,(y^+ - y^-)\bigr].
    \]

    The kernel is normalised jointly over the concatenated positives and
    negatives, both along the \(y\) axis and along the \(x\) axis (two softmaxes
    of the same logits, combined by a geometric mean), then cross-weighted so
    that \(V = W_+ y^+ - W_- y^-\). The construction is anti-symmetric,
    \(V_{p,q} = -V_{q,p}\), so \(V \equiv 0\) when the two sample sets coincide.

    Args:
        x: query points, shape ``(*, N, D)`` (leading dims are batched, e.g.
            spatial locations of a feature map).
        y_pos: positive samples, shape ``(*, P, D)``.
        y_neg: negative samples, shape ``(*, M, D)``.
        temperature: kernel temperature \(\tau > 0\), in the units of ``x``.
        log_weight: optional additive log-weights on the kernel, shape
            broadcastable to ``(*, N, P + M)`` (positive columns first). Use
            ``-inf`` to exclude a pair (e.g. a generated sample acting as its
            own negative) and ``log w`` to reweight one (e.g. unconditional
            negatives for guidance). A query with no valid pairs gets zero drift.

    Returns:
        The drift, shape ``(*, N, D)``.
    """
    n_pos = y_pos.shape[-2]
    y = torch.cat([y_pos, y_neg], dim=-2)
    logits = -torch.cdist(x, y) / temperature
    if log_weight is not None:
        logits = logits + log_weight
    valid = torch.isfinite(logits)
    logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)

    affinity = (logits.softmax(dim=-1) * logits.softmax(dim=-2)).sqrt() * valid
    a_pos, a_neg = affinity[..., :n_pos], affinity[..., n_pos:]
    w_pos = a_pos * a_neg.sum(dim=-1, keepdim=True)
    w_neg = a_neg * a_pos.sum(dim=-1, keepdim=True)
    return w_pos @ y_pos - w_neg @ y_neg


def _as_points(feature: torch.Tensor) -> torch.Tensor:
    """``(N, C)`` -> ``(1, N, C)``, ``(N, C, *spatial)`` -> ``(L, N, C)`` per location."""
    if feature.dim() == 2:
        return feature.unsqueeze(0)
    return feature.flatten(2).permute(2, 0, 1)


class DriftingLoss(BaseLoss):
    r"""Train a one-step generator by drifting its pushforward toward the data.

    A generator \(f_\theta\) maps noise \(\epsilon\) to a sample
    \(x = f_\theta(\epsilon) \sim q_\theta\) in one pass. Training regresses
    each sample onto its own drifted, frozen copy (Eq. 6),

    \[
    \mathcal{L} = \mathbb{E}_\epsilon\bigl\|f_\theta(\epsilon) -
        \mathrm{sg}\bigl(f_\theta(\epsilon) + V_{p,q_\theta}(f_\theta(\epsilon))\bigr)\bigr\|^2,
    \]

    where `drifting_field` attracts toward data \(p\) and repels from the
    generated batch \(q_\theta\) (each sample is excluded as its own negative).
    The loss *value* is \(\mathbb{E}\|V\|^2\), but no gradient passes through
    \(V\), which depends on \(q_\theta\). Optimiser steps move \(x\) toward
    \(x + V\), so the pushforward evolves during training and inference is a
    single call ``generator(noise, **cond)``. No interpolant, time, or coupling
    is involved.

    **Feature space.** With ``feature_fn`` the same loss is applied to
    features \(\phi_j(x)\) (Eq. 13, 14), with \(\phi_j(y^\pm)\) as
    positives/negatives, and summed over features. ``feature_fn(x)`` returns a
    tensor or a dict of tensors. A ``(N, C)`` tensor is one feature, a
    ``(N, C, *spatial)`` map gives one feature per location (sharing one
    normalisation, Appendix A.5/A.6). Gradients flow through ``feature_fn`` to
    the generator. Freeze its parameters yourself if it is a pretrained encoder.

    **Normalisation (Appendix A.6).** With ``normalize=True`` each feature is
    divided by a stop-gradient scale making the mean pairwise distance
    \(\sqrt{C}\), the temperature is scaled to \(\tau\sqrt{C}\), and each
    per-temperature drift is rescaled to unit mean square per channel before the
    drifts over ``temperatures`` are summed. The default temperatures
    ``(0.02, 0.05, 0.2)`` are the paper's values for this normalised setting.
    With ``normalize=False`` raw distances and drifts are used and the
    temperatures must match the data scale.
    Because every drift is rescaled to unit size, the normalised loss stays
    near a constant during training. Monitor progress with samples or with an
    unnormalised loss instead.

    **Per-class drift.** With ``group_key="y"``, ``cond["y"]`` labels both the
    generated samples (it is passed to the generator) and the rows of ``x1``.
    Drift is then computed within each class, as running the field once per
    label.

    **Guidance (Eq. 15, 16 and Appendix A.7).** Passing real ``unconditional``
    samples adds them as negatives with kernel weight
    \(w = \gamma\,n_\text{neg} / (N_\text{unc}(1-\gamma))\), where
    \(n_\text{neg}\) is the number of same-group generated negatives. The
    effective negative law is then
    \((1-\gamma)\,q_\theta(\cdot|c) + \gamma\,p_\text{data}(\cdot|\varnothing)\),
    so at equilibrium \(q_\theta(\cdot|c) = \alpha\,p(\cdot|c) - (\alpha-1)\,p(\cdot|\varnothing)\)
    with \(\alpha = 1/(1-\gamma)\). Guidance is training-time only. ``guidance``
    may be a per-sample tensor when the generator is conditioned on \(\alpha\).

    **Guarantees.** Only \(q = p \Rightarrow V = 0\) holds in general. The
    converse is proved in special cases (Gaussian kernel, or Gaussian \(p, q\)
    under the Laplacian kernel, Appendix D.1), so a small loss is not a
    certificate that \(q = p\). The paper needed a pretrained feature encoder for
    ImageNet, and mini-batch estimates of the normalised field are biased.

    References:
        Deng, Li, Li, Du and He, "Generative Modeling via Drifting" (NeurIPS
        2026), https://arxiv.org/abs/2602.04770.

    Args:
        temperatures: kernel temperature(s). Drifts are summed over them.
        feature_fn: optional feature extractor ``phi(x) -> tensor | dict``.
        include_raw: also apply the loss to the raw (flattened) output. Must be
            ``True`` when ``feature_fn`` is ``None``.
        normalize: apply the feature and drift normalisation of Appendix A.6.
        group_key: optional ``cond`` key holding per-sample class labels.
        noise_shape: per-sample noise shape. Defaults to ``x1.shape[1:]``.
    """

    def __init__(
        self,
        temperatures: Union[float, Sequence[float]] = (0.02, 0.05, 0.2),
        feature_fn: Optional[FeatureFn] = None,
        include_raw: bool = True,
        normalize: bool = True,
        group_key: Optional[str] = None,
        noise_shape: Optional[Sequence[int]] = None,
    ):
        if isinstance(temperatures, (int, float)):
            temperatures = (float(temperatures),)
        if not temperatures or min(temperatures) <= 0:
            raise ValueError(f"temperatures must be positive, got {temperatures}")
        if feature_fn is None and not include_raw:
            raise ValueError("include_raw must be True when feature_fn is None")
        self.temperatures = tuple(temperatures)
        self.feature_fn = feature_fn
        self.include_raw = include_raw
        self.normalize = normalize
        self.group_key = group_key
        self.noise_shape = tuple(noise_shape) if noise_shape is not None else None

    def _features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = {}
        if self.include_raw:
            feats["raw"] = x.flatten(1).unsqueeze(0)
        if self.feature_fn is not None:
            out = self.feature_fn(x)
            if isinstance(out, torch.Tensor):
                out = {"feature": out}
            feats.update({k: _as_points(v) for k, v in out.items()})
        return feats

    def _log_weight(
        self,
        n: int,
        n_unc: int,
        groups: Optional[torch.Tensor],
        guidance: Union[float, torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        """``(N, 2N + n_unc)`` log-weights for [positives, generated, unconditional]."""
        if groups is None:
            same = torch.ones(n, n, dtype=torch.bool, device=device)
        else:
            groups = groups.reshape(n)
            same = groups[:, None] == groups[None, :]
        not_self = ~torch.eye(n, dtype=torch.bool, device=device)
        neg = same & not_self
        log_w = [torch.zeros(n, n, device=device).masked_fill(~m, -torch.inf) for m in (same, neg)]
        if n_unc:
            gamma = torch.as_tensor(guidance, dtype=torch.float32, device=device).expand(n)
            if (gamma < 0).any() or (gamma >= 1).any():
                raise ValueError("guidance must lie in [0, 1)")
            w = gamma * neg.sum(dim=1) / (n_unc * (1 - gamma))
            log_w.append(w.log()[:, None].expand(n, n_unc))
        return torch.cat(log_w, dim=1)

    def _feature_loss(
        self,
        fx: torch.Tensor,
        f_pos: torch.Tensor,
        f_unc: Optional[torch.Tensor],
        log_w: torch.Tensor,
    ) -> torch.Tensor:
        channels = fx.shape[-1]
        with torch.no_grad():
            y_neg = fx.detach() if f_unc is None else torch.cat([fx.detach(), f_unc], dim=-2)
            scale, temp_scale = 1.0, 1.0
            if self.normalize:
                weight = log_w.exp().expand(fx.shape[0], -1, -1)
                dist = torch.cdist(fx.detach(), torch.cat([f_pos, y_neg], dim=-2))
                mean_dist = (dist * weight).sum() / weight.sum().clamp_min(1e-12)
                scale = (mean_dist / channels**0.5).clamp_min(1e-12)
                temp_scale = channels**0.5
            x_n, pos_n, neg_n = fx.detach() / scale, f_pos / scale, y_neg / scale
            drift = torch.zeros_like(x_n)
            for tau in self.temperatures:
                v = drifting_field(x_n, pos_n, neg_n, tau * temp_scale, log_weight=log_w)
                if self.normalize:
                    v = v / v.pow(2).mean().sqrt().clamp_min(1e-12)
                drift = drift + v
        pred = fx / scale
        return F.mse_loss(pred, (pred + drift).detach())

    def loss_terms(
        self,
        generator: nn.Module,
        x1: torch.Tensor,
        *,
        noise: Optional[torch.Tensor] = None,
        unconditional: Optional[torch.Tensor] = None,
        guidance: Union[float, torch.Tensor] = 0.0,
        **cond: Any,
    ) -> Dict[str, torch.Tensor]:
        """Return ``{"loss", <feature name>: per-feature loss, ...}``.

        Args:
            generator: one-step generator ``generator(noise, **cond) -> x``.
            x1: data batch (positives), shape ``(N, ...)``. ``N`` samples are
                generated per call.
            noise: optional generator input. Defaults to standard normal noise
                of shape ``(N, *noise_shape)``.
            unconditional: optional real samples from any class, used as
                weighted guidance negatives.
            guidance: mixing rate \\(\\gamma \\in [0, 1)\\), scalar or ``(N,)``.
            **cond: forwarded to the generator unchanged.
        """
        n = x1.shape[0]
        if noise is None:
            shape = self.noise_shape if self.noise_shape is not None else x1.shape[1:]
            noise = torch.randn(n, *shape, device=x1.device, dtype=x1.dtype)
        x = generator(noise, **cond)
        if x.shape != x1.shape:
            raise ValueError(f"generator output {tuple(x.shape)} != data {tuple(x1.shape)}")

        groups = cond[self.group_key] if self.group_key is not None else None
        n_unc = 0 if unconditional is None else unconditional.shape[0]
        log_w = self._log_weight(n, n_unc, groups, guidance, x1.device)

        feats_x = self._features(x)
        with torch.no_grad():
            feats_pos = self._features(x1)
            feats_unc = self._features(unconditional) if n_unc else {}

        terms = {
            name: self._feature_loss(fx, feats_pos[name], feats_unc.get(name), log_w)
            for name, fx in feats_x.items()
        }
        terms["loss"] = sum(terms.values())
        return terms

    def __call__(self, generator: nn.Module, x1: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.loss_terms(generator, x1, **kwargs)["loss"]


__all__ = ["DriftingLoss", "drifting_field"]
