"""Known-support thermal-contrast proxies; not radiometric liquid simulation.

Every randomized intervention is paired with the unchanged real grayscale
base. Labels/masks describe the injected contrast only. Nothing here
identifies pre-existing liquid, a dry region, or physical temperature.
The training and held-out geometry mechanisms differ; successful transfer
between them is still synthetic-to-synthetic, not real-spill evidence.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

PATCH = 8
MATERIAL_DELTA = 1 / 255
MIN_CHANGED_PIXELS = 32
FAMILIES = ('train', 'heldout')


def _smooth_step(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp(0, 1)
    return value.square() * (3 - 2 * value)


def _feather(rho: torch.Tensor, width: float = .26) -> torch.Tensor:
    # Exactly zero past the finite support; C1 transition on the ideal
    # continuous field. Only the sub-one-gray-level truncation is discrete.
    return _smooth_step((1 - rho) / width)


def _mean_where(value, mask):
    return (value * mask).sum((-2, -1)) / mask.sum((-2, -1)).clamp_min(1)


def _draw_fields(recipe: torch.Tensor, height: int, width: int, family: str):
    """Vectorized two-frame fields and recipe-derived scalar parameters."""
    n = len(recipe)
    dim = min(height, width)
    dtype, device = recipe.dtype, recipe.device
    r = dim * (.085 + .050 * recipe[:, 0])
    # Boundary margin covers both geometry families and nuisance families,
    # including their maximum frame-2 scale increase and center displacement.
    margin = 2.65 * r + 2
    cx = margin + recipe[:, 1] * (width - 2 * margin)
    cy = margin + recipe[:, 2] * (height - 2 * margin)
    polarity = torch.where(recipe[:, 3] < .5, -1., 1.).to(dtype)
    amplitude = .075 + .135 * recipe[:, 4]
    evolves = recipe[:, 5] < .5
    temporal_scale = torch.where(evolves, .82 + .36 * recipe[:, 6], 1.)
    temporal_amp = torch.where(evolves, .80 + .40 * recipe[:, 7], 1.)
    shift_x = torch.where(evolves, .22 * (recipe[:, 8] - .5) * r, 0.)
    shift_y = torch.where(evolves, .22 * (recipe[:, 9] - .5) * r, 0.)
    # Pixel centers, same coordinate system for both intervention arms.
    yy, xx = torch.meshgrid(torch.arange(height, device=device, dtype=dtype) + .5,
                            torch.arange(width, device=device, dtype=dtype) + .5, indexing='ij')
    radii = torch.stack((r, r * temporal_scale), 1)
    centers_x = torch.stack((cx, cx + shift_x), 1)
    centers_y = torch.stack((cy, cy + shift_y), 1)
    dx = (xx[None, None] - centers_x[:, :, None, None]) / radii[:, :, None, None]
    dy = (yy[None, None] - centers_y[:, :, None, None]) / radii[:, :, None, None]
    def rotate(angle):
        a = angle[:, None, None, None]
        return dx * a.cos() + dy * a.sin(), -dx * a.sin() + dy * a.cos()
    angle = 2 * math.pi * recipe[:, 10]
    u, v = rotate(angle)
    def expand(a):
        return a[:, None, None, None]
    if family == 'train':
        # Single star-convex lobed radial shape; randomly rotated anisotropy
        # and independent harmonic phases. Shape continuity is explicit.
        v = v / expand(.78 + .44 * recipe[:, 11])
        theta = torch.atan2(v, u)
        bound = (1 + .20 * torch.sin(3 * theta + expand(2 * math.pi * recipe[:, 12]))
                   + .13 * torch.cos(5 * theta + expand(2 * math.pi * recipe[:, 13]))
                   + .07 * torch.sin(7 * theta + expand(2 * math.pi * recipe[:, 14])))
        positive = _feather(torch.sqrt(u.square() + v.square()) / bound)
    else:
        # Held-out mechanism: smooth union of three displaced, anisotropic
        # independently oriented ellipses. Not radial-harmonic generation.
        a = expand(.78 + .20 * recipe[:, 16])
        b = expand(.44 + .18 * recipe[:, 17])
        e1 = _feather(torch.sqrt(((u + .46) / a).square() + ((v + .13) / b).square()))
        ang = expand(.35 + .80 * recipe[:, 18])
        ux, vx = u - .51, v + .02
        p = ux * ang.cos() + vx * ang.sin(); q = -ux * ang.sin() + vx * ang.cos()
        e2 = _feather(torch.sqrt((p / expand(.58 + .23 * recipe[:, 19])).square() +
                                 (q / expand(.48 + .17 * recipe[:, 20])).square()))
        e3 = _feather(torch.sqrt(((u + .06) / expand(.48 + .15 * recipe[:, 21])).square() +
                                 ((v - .54) / expand(.46 + .15 * recipe[:, 22])).square()))
        # Continuous fuzzy union; overlapping components cannot sum above 1.
        positive = 1 - (1 - e1) * (1 - e2) * (1 - e3)
    # Independently sampled nuisance orientations, same randomized center,
    # radii, time state, sign and nominal strength. Families have comparable
    # area and overlap centrally but distinct rectangular/stripe geometry.
    nu, nv = rotate(2 * math.pi * recipe[:, 23])
    kind = (3 * recipe[:, 24]).long().clamp(0, 2)
    def rectangle(w, h, vs=0.):
        return _feather(torch.maximum(nu.abs() / w, (nv - vs).abs() / h), .23)
    edge = rectangle(1.48, .47)  # elongated soft bar / edge-like support
    stripes = torch.maximum(rectangle(1.34, .25, -.38), rectangle(1.34, .25, .38))
    rect = rectangle(.96, .84)
    nuisance = torch.where(expand(kind == 0), edge, torch.where(expand(kind == 1), stripes, rect))
    # Shared low-frequency contrast modulation, not a pasted texture. Actual
    # thermal scenes can involve reflections, emissivity, motion, AGC and
    # nonlocal changes that this proxy intentionally does not model.
    modulation = .88 + .12 * torch.cos(expand(2 * math.pi * recipe[:, 25]) + .77 * dx + .39 * dy)
    positive = positive * modulation
    nuisance = nuisance * modulation
    # Match nominal integrated contrast: adjust nuisance intensity only
    # moderately and log remaining mismatch. Shape mass is not a label.
    mass_p = positive.sum((-2, -1)); mass_n = nuisance.sum((-2, -1)).clamp_min(1e-8)
    amp_ratio = (mass_p / mass_n).clamp(.85, 1.15)
    strength = torch.stack((amplitude, amplitude * temporal_amp), 1)
    desired_positive = positive * strength[:, :, None, None]
    desired_nuisance = nuisance * (strength * amp_ratio)[:, :, None, None]
    metadata = dict(radius_pixels=r, center_xy=torch.stack((centers_x, centers_y), -1),
                    requested_polarity=polarity, requested_amplitude=strength,
                    evolves=evolves, temporal_scale=temporal_scale,
                    temporal_amplitude_factor=temporal_amp,
                    positive_orientation_radians=angle,
                    nuisance_kind=kind, nuisance_amplitude_factor=amp_ratio,
                    soft_mass_positive=mass_p, soft_mass_nuisance=mass_n)
    return desired_positive, desired_nuisance, metadata


def _apply(x, desired, sign):
    sign = sign[:, None, None, None]
    headroom = torch.where(sign > 0, 1 - x, x) * .98
    limited = torch.minimum(desired, headroom)
    # Material change is at least one display-gray level; zero smaller tails
    # in the actual perturbed image too. Mask is measured from output later.
    delta = torch.where(limited >= MATERIAL_DELTA, limited * sign, 0.)
    return x + delta, desired > headroom


def _describe_output(x, output, headroom_limited, desired):
    delta = output - x
    changed = delta != 0
    pixels = changed.any(1)
    mask = F.avg_pool2d(pixels[:, None].to(dtype=x.dtype), PATCH, PATCH).squeeze(1)
    per_frame_count = changed.sum((-2, -1))
    active = desired > 0
    # Actual magnitude measures, conditioned on changed pixels plus global
    # full-image counterparts. Limiting headroom is recorded, never hidden.
    meta = dict(changed_pixels_union=pixels.sum((-2, -1)),
                changed_pixels_per_frame=per_frame_count,
                l1_changed_per_frame=_mean_where(delta.abs(), changed),
                rms_changed_per_frame=_mean_where(delta.square(), changed).sqrt(),
                l1_image_per_frame=delta.abs().mean((-2, -1)),
                rms_image_per_frame=delta.square().mean((-2, -1)).sqrt(),
                peak_absolute_delta_per_frame=delta.abs().amax((-2, -1)),
                actual_onset_l1=(delta[:, 1] - delta[:, 0]).abs().mean((-2, -1)),
                actual_onset_rms=(delta[:, 1] - delta[:, 0]).square().mean((-2, -1)).sqrt(),
                headroom_limited_fraction=_mean_where(headroom_limited.to(x.dtype), active),
                # No final [0,1] clamp is used; 'clipping' here means limited
                # requested contrast, not a saturated output pixel.
                clipping_fraction=_mean_where(headroom_limited.to(x.dtype), active))
    return mask, meta, pixels


@torch.no_grad()
def render_counterfactual(x: torch.Tensor, generator: torch.Generator, *, family: str = 'train', polarity_mode: str = 'both'):
    """Return positive, positive_mask, nuisance, nuisance_mask, metadata.

    x: float32/float64 [B,2,H,W], range [0,1], original unchanged.
    family: 'train' lobed radial; 'heldout' displaced ellipse union.
    generator: explicitly supplied generator on x.device, no global RNG.
    Masks [B,H//8,W//8]: fractions of pixels changed in *either* frame,
    derived from the rendered outputs (not geometric nominal supports).
    Base x is the clean-negative control only when caller has independently
    selected a clean-labeled base video. Never assign this label to real cold
    backgrounds. No IDs or labels enter the renderer.
    """
    if (x.ndim != 4 or x.shape[1] != 2 or x.shape[0] < 1 or min(x.shape[-2:]) < 64
            or any(d % PATCH for d in x.shape[-2:]) or x.dtype not in (torch.float32, torch.float64)):
        raise ValueError('Expected nonempty float32/64 [B,2,H,W], H,W divisible by 8 and >=64')
    if not isinstance(generator, torch.Generator) or generator.device != x.device:
        raise ValueError('Supplied generator must be on the same device as the image batch')
    if family not in FAMILIES:
        raise ValueError(f'Unknown geometry family {family!r}')
    if polarity_mode not in ('both','cold'):
        raise ValueError('Unknown polarity mode')
    if not bool(torch.isfinite(x).all() & (x >= 0).all() & (x <= 1).all()):
        raise ValueError('Input must be finite and in [0,1]')
    # Record generator state BEFORE drawing fixed-size randomness. A seed
    # alone would not reproduce a later batch in the same RNG stream.
    state = generator.get_state().clone()
    recipe = torch.rand((len(x), 26), dtype=x.dtype, device=x.device, generator=generator)
    if polarity_mode=='cold':
        recipe[:,3]=.25
    desired_p, desired_n, meta = _draw_fields(recipe, *x.shape[-2:], family)
    sign = meta['requested_polarity']
    # Cold-specific hypothesis: independently selected same-geometry bright
    # distractors supplement the dark regular-shape negatives.
    opposite = (recipe[:,15] < .5) if polarity_mode=='cold' else torch.zeros(len(x),device=x.device,dtype=torch.bool)
    desired_n=torch.where(opposite[:,None,None,None],desired_p,desired_n)
    nuisance_sign=torch.where(opposite,-sign,sign)
    positive, limit_p = _apply(x, desired_p, sign)
    nuisance, limit_n = _apply(x, desired_n, nuisance_sign)
    def support(output):
        return (output != x).any(1).sum((-2, -1))
    # Degenerate/saturated sources must not become false positive examples
    # with no actual intervention. Invert sign jointly in both arms if the
    # requested sign cannot create minimum support. Record the fallback.
    fallback = (support(positive) < MIN_CHANGED_PIXELS) | (support(nuisance) < MIN_CHANGED_PIXELS)
    if polarity_mode=='cold' and fallback.any():
        raise ValueError('Insufficient signed proxy/nuisance support in forced cold hypothesis; no sign flip')
    actual_sign = torch.where(fallback, -sign, sign)
    actual_nuisance_sign=torch.where(opposite,-actual_sign,actual_sign)
    positive, limit_p = _apply(x, desired_p, actual_sign)
    nuisance, limit_n = _apply(x, desired_n, actual_nuisance_sign)
    if bool(((support(positive) < MIN_CHANGED_PIXELS) | (support(nuisance) < MIN_CHANGED_PIXELS)).any()):
        raise ValueError('Insufficient common-sign material change; no silent relabeling or dropping')
    positive_mask, pm, pixels_p = _describe_output(x, positive, limit_p, desired_p)
    nuisance_mask, nm, pixels_n = _describe_output(x, nuisance, limit_n, desired_n)
    common = (pixels_p & pixels_n).sum((-2, -1))
    union = (pixels_p | pixels_n).sum((-2, -1)).clamp_min(1)
    meta.update(family=family, polarity_mode=polarity_mode, opposite_polarity_nuisance=opposite, actual_nuisance_polarity=actual_nuisance_sign, recipe=recipe, generator_initial_seed=generator.initial_seed(),
                generator_state_before=state, image_shape=list(x.shape), material_delta=MATERIAL_DELTA,
                actual_polarity=actual_sign, polarity_fallback=fallback,
                positive=pm, nuisance=nm, common_changed_pixels=common,
                support_iou=common.to(x.dtype)/union,
                changed_pixel_l1_mismatch=nm['l1_changed_per_frame']-pm['l1_changed_per_frame'],
                changed_pixel_rms_mismatch=nm['rms_changed_per_frame']-pm['rms_changed_per_frame'],
                domain_gap='Synthetic apparent-intensity contrast only; not calibrated LWIR radiation, liquid identity or real masks.')
    return positive, positive_mask, nuisance, nuisance_mask, meta
