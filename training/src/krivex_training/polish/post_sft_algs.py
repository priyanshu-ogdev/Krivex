"""Post-SFT flow-matching alignment algorithms: DiffusionNFT (ICLR 2026) & Pref-GRPO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .dora_sota import (
    _normalize_spatial_mask_4d,
    latent_focal_frequency_loss,
    latent_haar_frequency_loss,
)


@dataclass
class DiffusionNFTLossOutput:
    """Loss terms and implicit reward statistics returned by :func:`diffusion_nft_loss`."""

    loss: torch.Tensor
    nft_term: torch.Tensor
    anchor_term: torch.Tensor
    haar_term: torch.Tensor
    positive_fraction: float
    kl_term: torch.Tensor | None = None
    ffl_term: torch.Tensor | None = None


def pref_grpo_group_optimality(
    scores: torch.Tensor | list[float],
    *,
    temperature: float = 0.25,
    min_std: float = 1e-4,
) -> torch.Tensor:
    """Map a group of deterministic rollout scores into balanced optimality weights ``r in [0, 1]``.

    Blends group win-rate rank with temperature-scaled centered sigmoid (Pref-GRPO style)
    so reward scale shifts or tight clustering never collapse policy gradient variance.
    """
    s = scores if isinstance(scores, torch.Tensor) else torch.tensor(scores, dtype=torch.float32)
    s = s.float().flatten()
    n = s.numel()
    if n == 0:
        return s
    if n == 1:
        return torch.full_like(s, 0.5)

    # Fractional win rate inside group: for ties, average pairwise wins evenly at 0.5
    diff = s.unsqueeze(1) - s.unsqueeze(0)
    wins = (diff > 0).float() + 0.5 * (diff == 0).float()
    # Subtract self-comparison diagonal (0.5) and divide by (n - 1)
    win_rate = (wins.sum(dim=1) - 0.5) / float(n - 1)

    std = s.std(unbiased=False)
    if float(std) < min_std:
        return win_rate.clamp(0.0, 1.0)

    z = (s - s.mean()) / std.clamp(min=min_std)
    sig = torch.sigmoid(z / max(1e-3, float(temperature)))
    return (0.5 * win_rate + 0.5 * sig).clamp(0.02, 0.98)


def select_best_worst_pair(scores: list[float]) -> tuple[int, int, float]:
    """Select `(best_idx, worst_idx, score_margin)` from a rollout candidate list."""
    if len(scores) < 2:
        raise ValueError("Need at least 2 candidates to select a chosen/rejected pair")
    best_i = max(range(len(scores)), key=lambda i: scores[i])
    worst_i = min(range(len(scores)), key=lambda i: scores[i])
    return best_i, worst_i, float(scores[best_i] - scores[worst_i])


def diffusion_nft_loss(
    policy_v: torch.Tensor,
    old_v: torch.Tensor,
    target_v: torch.Tensor,
    optimality_r: torch.Tensor,
    *,
    noisy_latent: torch.Tensor | None = None,
    clean_latent: torch.Tensor | None = None,
    sigmas: torch.Tensor | None = None,
    beta: float = 1.0,
    anchor_weight: float = 0.05,
    anchor_mask: torch.Tensor | None = None,
    kl_weight: float = 0.02,
    haar_weight: float = 0.0,
    ffl_weight: float = 0.0,
    haar_sigma_cutoff: float = 0.65,
    spatial_mask: torch.Tensor | None = None,
) -> DiffusionNFTLossOutput:
    """Compute Negative-Aware Fine-Tuning (DiffusionNFT) loss directly on the forward flow path.

    Parameterizes implicit positive/negative velocity branches cleanly around the frozen
    reference policy velocity ``old_v`` without rolling back through multi-step SDE likelihoods:

      v_pos = (1 - beta) * old_v + beta * policy_v
      v_neg = (1 + beta) * old_v - beta * policy_v
      L_nft = E[ r * ||v_pos - target_v||^2 + (1 - r) * ||v_neg - target_v||^2 ]
    """
    pv = policy_v.float()
    ov = old_v.detach().float()
    tv = target_v.float()
    r = optimality_r.float().clamp(0.0, 1.0).reshape(-1, *([1] * (pv.ndim - 1)))

    v_pos = (1.0 - beta) * ov + beta * pv
    v_neg = (1.0 + beta) * ov - beta * pv

    pos_sq = (v_pos - tv) ** 2
    neg_sq = (v_neg - tv) ** 2
    weighted_sq = r * pos_sq + (1.0 - r) * neg_sq

    mask_4d: torch.Tensor | None = None
    if spatial_mask is not None:
        h, w = pv.shape[-2], pv.shape[-1]
        mask_4d = _normalize_spatial_mask_4d(spatial_mask, pv.shape[0], h, w, pv.device)
        m_apply = mask_4d.unsqueeze(2) if pv.ndim == 5 else mask_4d
        weighted_sq = weighted_sq * m_apply
        valid = m_apply.sum(dim=list(range(1, pv.ndim))).clamp(min=1.0) * float(pv.shape[1])
        nft_term = (weighted_sq.sum(dim=list(range(1, pv.ndim))) / valid).mean()
    else:
        nft_term = weighted_sq.reshape(pv.shape[0], -1).mean(dim=1).mean()

    anchor_term = pv.new_zeros(())
    if anchor_weight > 0.0:
        if anchor_mask is not None:
            am = anchor_mask.float().reshape(-1, *([1] * (pv.ndim - 1)))
            anc_sq = ((pv - tv) ** 2) * am
        else:
            anc_sq = ((pv - tv) ** 2) * r
        if mask_4d is not None:
            m_apply = mask_4d.unsqueeze(2) if pv.ndim == 5 else mask_4d
            anc_sq = anc_sq * m_apply
            valid = m_apply.sum(dim=list(range(1, pv.ndim))).clamp(min=1.0) * float(pv.shape[1])
            anchor_term = float(anchor_weight) * (anc_sq.sum(dim=list(range(1, pv.ndim))) / valid).mean()
        else:
            anchor_term = float(anchor_weight) * anc_sq.reshape(pv.shape[0], -1).mean(dim=1).mean()

    kl_term = pv.new_zeros(())
    if kl_weight > 0.0:
        kl_sq = (pv - ov) ** 2
        if mask_4d is not None:
            m_apply = mask_4d.unsqueeze(2) if pv.ndim == 5 else mask_4d
            kl_sq = kl_sq * m_apply
            valid = m_apply.sum(dim=list(range(1, pv.ndim))).clamp(min=1.0) * float(pv.shape[1])
            kl_term = float(kl_weight) * (kl_sq.sum(dim=list(range(1, pv.ndim))) / valid).mean()
        else:
            kl_term = float(kl_weight) * kl_sq.reshape(pv.shape[0], -1).mean(dim=1).mean()

    haar_term = pv.new_zeros(())
    ffl_term = pv.new_zeros(())
    if (haar_weight > 0.0 or ffl_weight > 0.0) and noisy_latent is not None and clean_latent is not None and sigmas is not None:
        # Apply frequency sharpness regularization ONLY toward positive / anchor samples (r >= 0.5)
        pos_sel = (optimality_r.float().flatten() >= 0.5).float()
        if float(pos_sel.sum()) > 0.0:
            eff_mask = pos_sel.reshape(-1, 1, 1, 1)
            if mask_4d is not None:
                eff_mask = eff_mask * mask_4d
            if haar_weight > 0.0:
                haar_term = float(haar_weight) * latent_haar_frequency_loss(
                    policy_v,
                    clean_latent,
                    noisy_latent,
                    sigmas,
                    sigma_cutoff=haar_sigma_cutoff,
                    levels=2,
                    spatial_mask=eff_mask,
                )
            if ffl_weight > 0.0:
                ffl_term = float(ffl_weight) * latent_focal_frequency_loss(
                    policy_v,
                    clean_latent,
                    noisy_latent,
                    sigmas,
                    sigma_cutoff=haar_sigma_cutoff,
                    spatial_mask=eff_mask,
                )

    total = nft_term + anchor_term + kl_term + haar_term + ffl_term
    return DiffusionNFTLossOutput(
        loss=total,
        nft_term=nft_term.detach(),
        anchor_term=anchor_term.detach(),
        haar_term=haar_term.detach(),
        positive_fraction=float((optimality_r.float() >= 0.5).float().mean().item()),
        kl_term=kl_term.detach(),
        ffl_term=ffl_term.detach(),
    )


def summarize_group_rewards(breakdowns: list[dict[str, Any]]) -> dict[str, float]:
    """Compute compact batch telemetry averages across verifier breakdowns."""
    if not breakdowns:
        return {}
    keys = [k for k, v in breakdowns[0].items() if isinstance(v, (int, float))]
    return {k: round(sum(float(b[k]) for b in breakdowns) / len(breakdowns), 4) for k in keys}
