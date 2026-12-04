"""Source-balanced consistency at exactly unmodified synthetic cells.

The only reference is the same unchanged input window before a *known*
synthetic intervention. This is not real spill supervision or a declaration
that any actual cold/bright region is background. It constrains score
propagation away from actual generated support within the 64px window.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _unchanged(masks: torch.Tensor) -> torch.Tensor:
    if masks.ndim != 4 or masks.shape[1:] != (4, 4, 4):
        raise ValueError('Expected masks [B,4 variants,4,4]')
    if not bool(torch.isfinite(masks).all() & (masks >= 0).all() & (masks <= 1).all()):
        raise ValueError('Masks must contain finite exact occupancy fractions in [0,1]')
    # A partly changed cell is never a consistency target. No tolerance or
    # approximate geometric mask; support comes from actual changed pixels.
    return masks == 0


def context_invariance_count(masks: torch.Tensor) -> int:
    """Count sources with at least one untouched cell in any real variant."""
    return int(_unchanged(masks).any(dim=(1, 2, 3)).sum())


def context_invariance_sum(scores: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return additive source means and their valid-source count.

    scores: [B,6,2,4,4], variants base, dark, bright, dark nuisance,
    bright nuisance, independent random window; heads dark and bright.
    masks: [B,4,4,4], changed pixel occupancy in the four intervened windows.

    For each source with at least one mask==0 cell, compute

        sum_{v=1..4,h=1..2,c:mask_vc=0} SmoothL1(z_vhc-z_0hc, 0)
        / (2 * sum_{v=1..4,c} [mask_vc=0]).

    Source means are summed, not averaged by chunk size. The caller sums
    these values/counts across all chunks (and ranks, where applicable)
    before reduction. Global count=0 requires explicit abstention. Base
    scores remain differentiable, and the independent random window never
    participates. At changed cells, only any independently unchanged other
    intervention can constrain that cell's base score.
    """
    if (scores.ndim != 5 or scores.shape[1:] != (6, 2, 4, 4)
            or masks.ndim != 4 or scores.shape[0] != masks.shape[0]):
        raise ValueError('Expected aligned scores [B,6,2,4,4] and masks [B,4,4,4]')
    if scores.device != masks.device or not scores.is_floating_point():
        raise ValueError('Require floating scores and masks on the same device')
    unchanged = _unchanged(masks)
    n = unchanged.sum(dim=(1, 2, 3))
    valid = n > 0
    # Mask before the pointwise operation; no target or gradient is formed at
    # any changed cell, including fractional occupancy. Keep both base and
    # intervened logits in the differentiable graph.
    diff = torch.where(unchanged[:, :, None], scores[:, 1:5] - scores[:, 0:1], 0.)
    element = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction='none', beta=1.)
    # Filter valid rows *before* dividing. Empty selection gives a graph-
    # connected scalar zero and count 0 without inventing a denominator.
    numerator = element.sum(dim=(1, 2, 3, 4))
    source_means = numerator[valid] / (2 * n[valid]).to(numerator.dtype)
    return source_means.sum(), int(valid.sum())
