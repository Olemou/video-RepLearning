"""Paired dark/bright synthetic thermal-contrast proxies on the same base.

This uses the earlier, hash-pinned geometric renderer. Geometry, time state,
position and nominal amplitude are identical across both polarity signs.
Consequently the two signs differ only by the signed intervention and
available pixel headroom. No real liquid identity, masks, radiometric or
physical temperature claims are implied by the synthetic supports.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

PATCH = 16
VARIANT_ORDER = ('base', 'dark', 'bright', 'dark_nuisance', 'bright_nuisance')
MASK_ORDER = VARIANT_ORDER[1:]
POLARITIES = (-1, 1, -1, 1)
# Explicit sibling-source import rather than an ambiguous import `renderer`
# resolved through whichever experiment happens to be first on PYTHONPATH.
_RENDERER_PATH = Path(__file__).resolve().parents[1] / 'spill_local_counterfactual' / 'renderer.py'
RENDERER_SOURCE_SHA256 = '2362f9899ea5faac67995267ef6369cc6cbf504ff1edf9c18f5a305e96874a60'
if hashlib.sha256(_RENDERER_PATH.read_bytes()).hexdigest() != RENDERER_SOURCE_SHA256:
    raise RuntimeError('Previous synthetic geometry renderer changed; explicitly review before updating pinned hash')
_spec = importlib.util.spec_from_file_location('_pinned_local_counterfactual_renderer', _RENDERER_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f'Cannot import pinned geometry renderer {_RENDERER_PATH}')
_prior = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_prior)
MATERIAL_DELTA = _prior.MATERIAL_DELTA
MIN_CHANGED_PIXELS = _prior.MIN_CHANGED_PIXELS


@torch.no_grad()
def render_dual(x: torch.Tensor, generator: torch.Generator, family: str = 'train'):
    """Return `(variants, masks, metadata)` using explicit device-local RNG.

    x: float32/64 [B,2,H,W] in [0,1], H and W divisible by 16, >=64.
    projected variants: [B,5,2,H,W], order base, dark, bright, dark regular
    nuisance, bright regular nuisance.
    masks: [B,4,H//16,W//16], exact changed pixel union fractions over both
    frames, in matching order omitting base. Material changes below one
    display gray level are already zeroed by the pinned renderer.

    A missing signed support is *not* a negative or a flipped intervention.
    `support_valid` and `inner_patch_count` metadata expose actual support.
    For losses defined on inner cells >=0.5, callers must also require a
    nonzero count for the respective cell set (including pair intersections).
    The base is only a known-clean control if the caller has independently
    selected a clean-labeled source. No real cold patch gets a target here.
    """
    if (x.ndim != 4 or x.shape[0] < 1 or x.shape[1] != 2 or min(x.shape[-2:]) < 64
            or any(d % PATCH for d in x.shape[-2:]) or x.dtype not in (torch.float32, torch.float64)):
        raise ValueError('Expected nonempty float32/64 [B,2,H,W], H,W divisible by 16 and >=64')
    if not isinstance(generator, torch.Generator) or generator.device != x.device:
        raise ValueError('Generator must match image batch device')
    if family not in _prior.FAMILIES:
        raise ValueError(f'Unknown geometry family {family!r}')
    if not bool(torch.isfinite(x).all() & (x >= 0).all() & (x <= 1).all()):
        raise ValueError('Input must be finite and in [0,1]')

    # Preserve the exact previous random geometry mechanism with one draw
    # per base. Recipe slot 3 formerly sampled the sign; it is intentionally
    # unused in this paired experiment and retained for deterministic replay.
    state = generator.get_state().clone()
    recipe = torch.rand((len(x),26), dtype=x.dtype, device=x.device, generator=generator)
    desired_positive, desired_nuisance, geometry = _prior._draw_fields(recipe, *x.shape[-2:], family)
    geometry.pop('requested_polarity')

    outputs = [x]
    masks, support, arms, pixels_by_arm = [], [], {}, []
    for name, polarity, desired in zip(MASK_ORDER, POLARITIES,
                                       (desired_positive, desired_positive, desired_nuisance, desired_nuisance)):
        sign = x.new_full((len(x),), polarity)
        output, limited = _prior._apply(x, desired, sign)
        # Reuse identical previous measurement quantities, but compute the
        # exact union at native 16-pixel grid (not interpolated 8px masks).
        _, measurements, pixels = _prior._describe_output(x, output, limited, desired)
        native = F.avg_pool2d(pixels[:,None].to(x.dtype), PATCH, PATCH).squeeze(1)
        valid = measurements['changed_pixels_union'] >= MIN_CHANGED_PIXELS
        measurements.update(polarity=polarity, support_valid=valid,
                            support_empty=measurements['changed_pixels_union']==0,
                            inner_patch_count=(native>=.5).sum((-2,-1)),
                            requested_peak_per_frame=desired.amax((-2,-1)))
        outputs.append(output)
        masks.append(native)
        support.append(valid)
        arms[name] = measurements
        pixels_by_arm.append(pixels)

    masks = torch.stack(masks, dim=1)
    # Pairwise metadata never converts missing support into class absence.
    # Sign differences in actual headroom can reduce overlap despite exactly
    # identical nominal geometry. Report overlaps and matched inner counts.
    comparisons = {}
    for left,right in ((0,1),(2,3),(0,2),(1,3)):
        a,b = MASK_ORDER[left],MASK_ORDER[right]
        pa,pb = pixels_by_arm[left],pixels_by_arm[right]
        n_common = (pa & pb).sum((-2,-1))
        n_union = (pa | pb).sum((-2,-1))
        comparisons[f'{a}__{b}'] = dict(common_changed_pixels=n_common,
            support_iou=n_common.to(x.dtype)/n_union.clamp_min(1),
            support_iou_defined=n_union>0,
            common_inner_patch_count=((masks[:,left]>=.5)&(masks[:,right]>=.5)).sum((-2,-1)),
            changed_pixel_l1_difference=arms[a]['l1_changed_per_frame']-arms[b]['l1_changed_per_frame'],
            changed_pixel_rms_difference=arms[a]['rms_changed_per_frame']-arms[b]['rms_changed_per_frame'])
    metadata = dict(**geometry, variant_order=VARIANT_ORDER, mask_order=MASK_ORDER,
                    polarities=POLARITIES, family=family, recipe=recipe,
                    unused_recipe_slots=(3,), generator_initial_seed=generator.initial_seed(),
                    generator_state_before=state, image_shape=list(x.shape),
                    renderer_source_sha256=RENDERER_SOURCE_SHA256,
                    renderer_source_relative_path='experiments/spill_local_counterfactual/renderer.py',
                    material_delta=MATERIAL_DELTA, patch_size=PATCH,
                    minimum_changed_pixels=MIN_CHANGED_PIXELS,
                    support_valid=torch.stack(support,dim=1),
                    inner_patch_count=(masks>=.5).sum((-2,-1)),
                    changed_pixels_union=torch.stack([arms[name]['changed_pixels_union'] for name in MASK_ORDER],1),
                    headroom_limited_fraction=torch.stack([arms[name]['headroom_limited_fraction'] for name in MASK_ORDER],1),
                    arms=arms, comparisons=comparisons, sign_fallback=False,
                    domain_gap='Synthetic signed apparent-intensity proxy only; not calibrated temperature or true liquid. Missing actual signed support must abstain.')
    return torch.stack(outputs,dim=1), masks, metadata
