#!/usr/bin/env python3
"""P2: registered apparent-intensity change audit, not a liquid detector.

No model, optimizer, annotation or dry-reference assumption. Decode a fixed
set of actual source frame indices; align to a middle-frame coordinate system,
compensate identifiable global affine rendering changes, and measure replicated
changes between chronological halves. Motion/registration/MAD checks can reject
some nuisances, but cannot prove that a residual is liquid.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import warnings

# This standalone CPU diagnostic never allocates a GPU and bounds BLAS and
# ffmpeg threads. Do this before importing their Python clients.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import scipy

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INVENTORY = ROOT / "reports/experiments/spill_context_locality_20261106/dataset/results.json"
DEFAULT_SPLIT = ROOT / "reports/experiments/trajectory_80_sources_real_ddp_all_losses_20261021/training/report.json"
WIDTH, HEIGHT = 256, 192
SAMPLES = 36
SEED = 239
NULL_REPEATS = 5
# Fixed measurement rules, not optimized on any of the prior failure videos.
MAX_SHIFT = 8
MIN_PHASE_PEAK = 0.035
MIN_PHASE_RATIO = 1.12
MIN_TEXTURE_CORRELATION = 0.30
MAX_MEDIAN_RESIDUAL_FRACTION = 0.10
MIN_FRAME_FRACTION = 0.75
MIN_OVERLAP_FRACTION = 0.60
MAD_MULTIPLIER = 3.0
MIN_COMPONENT_PIXELS = 16
MAX_REJECTED_RUN = 2
MIN_PAIR_TEXTURE_CORRELATION = 0.20
MAX_PAIR_RESIDUAL_FRACTION = 0.15


def sha256(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as stream:
        for b in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            d.update(b)
    return d.hexdigest()


def read_sources(manifest: Path, inventory: Path, split: Path) -> list[dict]:
    """Verify live source hashes, group exact aliases, prefer study IDs."""
    inv = json.loads(inventory.read_text())
    manifest_hash = sha256(manifest)
    if inv["manifest_sha256"] != manifest_hash:
        raise ValueError("Manifest differs from saved byte-hash inventory")
    by_id = {r["video_id"]: r for r in inv["source_rows"]}
    spec = json.loads(split.read_text())
    train = set(spec["train_source_ids"])
    selection = set(spec["validation_source_ids"])
    if train & selection:
        raise ValueError("Overlapping study IDs")
    groups = {}
    seen = set()
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        name = row["video_id"]
        if name in seen or name not in by_id:
            raise ValueError(f"Duplicate or unknown source ID: {name}")
        seen.add(name)
        if row["category"] not in ("clean", "cold") or row["label"] != int(row["category"] == "cold"):
            raise ValueError(f"Unexpected category/label: {name}")
        if row["width"] * 3 != row["height"] * 4:
            raise ValueError("This measurement is restricted to the documented 4:3 corpus")
        path = manifest.parent / row["video_path"]
        digest = sha256(path)
        old = by_id[name]
        if digest != old["sha256"]:
            raise ValueError(f"Source hash mismatch: {name}")
        if any(row[k] != old[k] for k in ("num_frames", "width", "height", "fps", "label")):
            raise ValueError(f"Source metadata mismatch: {name}")
        row.update(sha256=digest, path=str(path), split="train" if name in train else
                   "selection" if name in selection else "source_excluded")
        groups.setdefault(digest, []).append(row)
    if seen != set(by_id) or not train | selection <= seen:
        raise ValueError("Manifest/inventory/split disagree")
    selected = []
    for group in groups.values():
        if len({r["label"] for r in group}) != 1:
            raise ValueError("Cross-label byte duplicate")
        study = [r for r in group if r["split"] != "source_excluded"]
        if len(study) > 1:
            raise ValueError("Study contains byte-identical aliases")
        row = study[0] if study else sorted(group, key=lambda r: r["video_id"])[0]
        selected.append(dict(row, byte_aliases=sorted(r["video_id"] for r in group)))
    if len(selected) != inv["unique_byte_sources"]:
        raise ValueError("Unique-byte source count changed")
    return sorted(selected, key=lambda r: r["video_id"])


def source_indices(num_frames: int, count: int = SAMPLES) -> np.ndarray:
    if count < 8 or count % 4 or num_frames < count:
        raise ValueError("Need distinct uniformly sampled frames and four equal temporal subsets")
    indices = np.rint(np.linspace(0, num_frames - 1, count)).astype(int)
    if len(np.unique(indices)) != count:
        raise ValueError("Sampling repeats are forbidden")
    return indices


def decode_gray(path: Path, indices: np.ndarray) -> tuple[np.ndarray, list[str]]:
    # Frame number n is decoded display order. No invented physical capture time.
    selector = "+".join(f"eq(n\\,{int(i)})" for i in indices)
    command = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "1",
               "-filter_threads", "1", "-i", str(path), "-an", "-sn",
               "-vf", f"select={selector},scale={WIDTH}:{HEIGHT}:flags=bilinear,format=gray",
               "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
    data = subprocess.run(command, check=True, capture_output=True, timeout=60).stdout
    expected = len(indices) * HEIGHT * WIDTH
    if len(data) != expected:
        raise RuntimeError(f"Distinct selected frame count differs: {len(data)} != {expected}")
    return np.frombuffer(data, np.uint8).reshape(len(indices), HEIGHT, WIDTH), command


def highpass(image: np.ndarray) -> np.ndarray:
    return image - ndi.gaussian_filter(image, sigma=2.0)


def phase_shift(reference: np.ndarray, moving: np.ndarray,
                max_shift: int = MAX_SHIFT) -> tuple[tuple[int, int], dict]:
    """Integer translation to apply to moving (noncircular output later).

    The global phase peak must be small-displacement and unambiguous.
    Texture/photometric checks after registration are separate safeguards,
    not a proof of scene identity or occlusion-free alignment.
    """
    a, b = highpass(reference), highpass(moving)
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.fft2(a * window), np.fft.fft2(b * window)
    cross = fa * fb.conj()
    magnitude = np.abs(cross)
    if magnitude.max() <= 1e-10:
        return (0, 0), dict(phase_peak=0.0, phase_ratio=0.0, phase_pass=False)
    normalized = np.divide(cross, magnitude, out=np.zeros_like(cross),
                           where=magnitude > magnitude.max() * 1e-8)
    corr = np.fft.ifft2(normalized).real
    y, x = np.unravel_index(corr.argmax(), corr.shape)
    peak = float(corr[y, x])
    other = corr.copy()
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            other[(y + dy) % a.shape[0], (x + dx) % a.shape[1]] = -np.inf
    ratio = peak / max(float(other.max()), 1e-8)
    shift = (int(y if y <= a.shape[0] // 2 else y - a.shape[0]),
             int(x if x <= a.shape[1] // 2 else x - a.shape[1]))
    accepted = bool(max(map(abs, shift)) <= max_shift and
                    peak >= MIN_PHASE_PEAK and ratio >= MIN_PHASE_RATIO)
    return shift, dict(phase_peak=peak, phase_ratio=ratio, phase_pass=accepted)


def robust_affine(reference: np.ndarray, moving: np.ndarray,
                  support: np.ndarray) -> tuple[float, float, float, bool]:
    """Trimmed least-squares gain/offset on spatially distributed pixels.

    Fit reference ~= gain*moving + offset. The central reference defines a
    rendering coordinate system, not a verified dry frame.
    """
    mask = support[::2, ::2] & np.isfinite(moving[::2, ::2])
    x = moving[::2, ::2][mask].astype(np.float64)
    y = reference[::2, ::2][mask].astype(np.float64)
    if len(x) == 0:
        return 1.0, 0.0, float("inf"), False
    span = float(np.quantile(y, .95) - np.quantile(y, .05))
    if len(x) < 100 or span <= 1e-3 or np.std(x) <= 1e-5:
        return 1.0, 0.0, float("inf"), False
    keep = np.ones(len(x), dtype=bool)
    gain, offset = 1.0, 0.0
    for _ in range(4):
        xx, yy = x[keep], y[keep]
        xc, yc = xx - xx.mean(), yy - yy.mean()
        denominator = np.dot(xc, xc)
        if len(xx) < 100 or denominator <= 1e-12:
            return 1.0, 0.0, float("inf"), False
        gain = float(np.dot(xc, yc) / denominator)
        offset = float(yy.mean() - gain * xx.mean())
        residual = np.abs(gain * x + offset - y)
        keep = residual <= np.quantile(residual, .75)
    error = float(np.median(np.abs(gain * x + offset - y)) / span)
    return gain, offset, error, bool(0.4 <= gain <= 2.5 and error <= MAX_MEDIAN_RESIDUAL_FRACTION)


def align_frames(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict], float]:
    """Per-frame reference registration; rejected frames are NaN throughout."""
    frames = np.asarray(frames, dtype=np.float32)
    n, h, w = frames.shape
    reference = frames[n // 2]
    scale = float(np.quantile(reference, .95) - np.quantile(reference, .05))
    aligned = np.full_like(frames, np.nan)
    accepted = np.zeros(n, dtype=bool)
    records = []
    ref_hp = highpass(reference)
    for i, moving in enumerate(frames):
        shift, quality = phase_shift(reference, moving)
        record = dict(index_in_sample=i, shift_yx=list(shift), **quality,
                      texture_correlation=None, gain=None, offset=None,
                      median_residual_fraction=None, accepted=False)
        if not quality["phase_pass"] or scale <= 1e-3:
            records.append(record)
            continue
        shifted = ndi.shift(moving, shift, order=1, mode="constant",
                            cval=np.nan, prefilter=False)
        support = np.isfinite(shifted)
        # Exclude the shifted border before texture matching, since filling
        # a NaN can induce false high-pass edges. No wraparound pixels.
        inner = ndi.binary_erosion(support, iterations=5)
        if inner.mean() < MIN_OVERLAP_FRACTION:
            records.append(record)
            continue
        mov_hp = highpass(np.where(support, shifted, reference))
        x, y = mov_hp[inner].astype(np.float64), ref_hp[inner].astype(np.float64)
        x -= x.mean(); y -= y.mean()
        norm = np.sqrt(np.dot(x, x) * np.dot(y, y))
        correlation = float(np.dot(x, y) / norm) if norm > 1e-12 else 0.0
        gain, offset, median_residual, affine_ok = robust_affine(reference, shifted, inner)
        ok = bool(affine_ok and correlation >= MIN_TEXTURE_CORRELATION)
        record.update(texture_correlation=correlation, gain=gain, offset=offset,
                      median_residual_fraction=median_residual if np.isfinite(median_residual) else None,
                      accepted=ok)
        if ok:
            aligned[i] = np.where(inner, gain * shifted + offset, np.nan)
            accepted[i] = True
        records.append(record)
    return aligned, accepted, records, scale


def screen_scene_continuity(aligned: np.ndarray, accepted: np.ndarray, scale: float) -> dict:
    """Conservative sampled-continuity screen, not continuous scene verification.

    Long gaps of rejected registrations or adjacent accepted frames with
    simultaneous large apparent-intensity mismatch and weak texture
    correspondence are reasons to abstain. This can reject valid but
    strongly changing scenes and miss cuts that occur between samples.
    """
    longest, run = 0, 0
    for ok in accepted:
        run = 0 if ok else run + 1
        longest = max(longest, run)
    breaks, checked, records = [], 0, []
    for i in range(len(aligned)-1):
        if not (accepted[i] and accepted[i+1]) or scale <= 1e-3:
            continue
        a, b = aligned[i], aligned[i+1]
        overlap = np.isfinite(a) & np.isfinite(b)
        valid = ndi.binary_erosion(overlap, iterations=5)
        if overlap.mean() < MIN_OVERLAP_FRACTION or valid.sum() < 100:
            breaks.append(i)
            records.append(dict(left_sample=i, status="insufficient_pair_overlap"))
            continue
        x = highpass(np.nan_to_num(a))[valid].astype(np.float64)
        y = highpass(np.nan_to_num(b))[valid].astype(np.float64)
        x -= x.mean(); y -= y.mean()
        norm = np.sqrt(np.dot(x, x) * np.dot(y, y))
        corr = float(np.dot(x, y) / norm) if norm > 1e-12 else 0.
        residual = float(np.median(np.abs(a[valid]-b[valid]))/scale)
        suspect = corr < MIN_PAIR_TEXTURE_CORRELATION and residual > MAX_PAIR_RESIDUAL_FRACTION
        if suspect:
            breaks.append(i)
        checked += 1
        records.append(dict(left_sample=i, status="suspect" if suspect else "pass",
                            texture_correlation=corr, median_residual_fraction=residual))
    return dict(passed=longest <= MAX_REJECTED_RUN and not breaks,
                longest_rejected_run=longest, checked_adjacent_pairs=checked,
                suspected_breaks=breaks, adjacent_pair_records=records)


def _median_and_mad(frames: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    subset = frames[indices]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        median = np.nanmedian(subset, axis=0)
        mad = np.nanmedian(np.abs(subset - median), axis=0)
    support = np.isfinite(subset).sum(axis=0) >= np.ceil(MIN_FRAME_FRACTION * len(indices))
    return median, mad, support


def change_field(aligned: np.ndarray, accepted: np.ndarray, scale: float,
                 order: np.ndarray | None = None) -> dict:
    """Replicated signed early/late median displacement minus MAD.

    A and B contain disjoint interleaved frame indices from each half.
    Both must support the same direction; temporally unstable pixels
    contribute zero excess, not verified dry. Absence is not material truth.
    """
    n, h, w = aligned.shape
    if n < 8 or n % 4:
        raise ValueError("Need four equal temporal subsets")
    order = np.arange(n) if order is None else np.asarray(order)
    if order.shape != (n,) or not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("Order must permute all sampled frame positions")
    early, late = order[:n // 2], order[n // 2:]
    groups = [early[::2], late[::2], early[1::2], late[1::2]]
    counts = [int(accepted[g].sum()) for g in groups]
    empty = np.zeros((h, w), dtype=np.float32)
    invalid = np.zeros((h, w), dtype=bool)
    if scale <= 1e-3 or any(c < np.ceil(MIN_FRAME_FRACTION * len(g)) for c, g in zip(counts, groups)):
        return dict(score=empty, support=invalid, delta_a=empty.copy(), delta_b=empty.copy(),
                    within_noise=empty.copy(), counts=counts, status="abstain_temporal_support")
    medians, noises, supports = zip(*(_median_and_mad(aligned, g) for g in groups))
    support = np.logical_and.reduce(supports)
    delta_a = (medians[1] - medians[0]) / scale
    delta_b = (medians[3] - medians[2]) / scale
    noise = np.maximum.reduce(noises) / scale
    supported = support & np.isfinite(delta_a) & np.isfinite(delta_b) & np.isfinite(noise)
    sign_agree = delta_a * delta_b > 0
    magnitude = np.maximum(0.0, np.minimum(abs(delta_a), abs(delta_b)) - MAD_MULTIPLIER * noise)
    score = np.where(supported & sign_agree, np.sign(delta_a) * magnitude, 0.0).astype(np.float32)
    status = "measured" if supported.mean() >= MIN_OVERLAP_FRACTION else "abstain_spatial_support"
    return dict(score=score, support=supported, delta_a=np.where(supported, delta_a, 0),
                delta_b=np.where(supported, delta_b, 0), within_noise=np.where(supported, noise, 0),
                counts=counts, status=status)


def q99(field: dict) -> float | None:
    if field["status"] != "measured" or not field["support"].any():
        return None
    return float(np.quantile(np.abs(field["score"][field["support"]]), .99))


def component_support(score: np.ndarray, valid: np.ndarray, threshold: float) -> np.ndarray:
    """Retain only contiguous same-sign excess components of minimum area."""
    output = np.zeros(score.shape, dtype=bool)
    for sign in (-1, 1):
        labels, count = ndi.label(valid & (score * sign > threshold))
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        sizes[0] = 0
        output |= sizes[labels] >= MIN_COMPONENT_PIXELS
    return output


def compare_gain_control(field: dict, changed: dict, records: list[dict],
                         changed_records: list[dict]) -> dict:
    common = field["support"] & changed["support"]
    a, b = field["score"][common], changed["score"][common]
    denom = float(np.mean(abs(a))) if len(a) else 0.0
    return dict(status_equal=field["status"] == changed["status"],
                frame_acceptance_equal=all(x["accepted"] == y["accepted"]
                                           for x, y in zip(records, changed_records)),
                accepted_shift_equal=all(x["shift_yx"] == y["shift_yx"]
                                         for x, y in zip(records, changed_records)
                                         if x["accepted"] and y["accepted"]),
                support_agreement=float(np.mean(field["support"] == changed["support"])),
                common_support_fraction=float(common.mean()),
                mean_absolute_score_change=float(np.mean(abs(a - b))) if len(a) else None,
                relative_l1_change=float(np.mean(abs(a - b)) / denom) if denom > 1e-10 else None,
                q99_original=q99(field), q99_transformed=q99(changed))


def measure(frames: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray, list[dict], float, dict]:
    aligned, accepted, records, scale = align_frames(frames)
    field = change_field(aligned, accepted, scale)
    continuity = screen_scene_continuity(aligned, accepted, scale)
    if field["status"] == "measured" and not continuity["passed"]:
        field["status"] = "abstain_scene_continuity"
    return field, aligned, accepted, records, scale, continuity


def frame_varying_affine(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed, clipping-free integer-sample-varying gain and offset control."""
    k = np.arange(len(frames), dtype=np.float32)
    gain = .65 + .20 * (k % 5) / 4
    offset = .05 + .07 * (k % 7) / 6
    return frames * gain[:, None, None] + offset[:, None, None], gain, offset


def analyze_source(gray: np.ndarray, seed: int) -> tuple[dict, dict]:
    frames = gray.astype(np.float32) / 255.0
    field, aligned, accepted, records, scale, continuity = measure(frames)
    rng = np.random.default_rng(seed)
    null_q99, null_orders, null_status = [], [], []
    for _ in range(NULL_REPEATS):
        order = rng.permutation(len(frames))
        null = change_field(aligned, accepted, scale, order)
        null_orders.append(order.tolist())
        null_q99.append(q99(null))
        null_status.append(null["status"])
    # Exact clipping-free transform on FLOAT decoded pixels; not a simulated
    # physical temperature change or a re-encoded MP4.
    changed, _, _, records2, _, _ = measure(frames * .7 + .1)
    control = compare_gain_control(field, changed, records, records2)
    varying_input, gain, offset = frame_varying_affine(frames)
    variable, _, _, variable_records, _, variable_continuity = measure(varying_input)
    variable_control = compare_gain_control(field, variable, records, variable_records)
    variable_control.update(gains=gain.tolist(), offsets=offset.tolist(),
                            registration_records=variable_records,
                            scene_continuity=variable_continuity)
    measured = q99(field)
    valid_null = [v for v in null_q99 if v is not None]
    summary = dict(status=field["status"], q99_abs_change=measured,
                   accepted_frames=int(accepted.sum()), frame_records=records,
                   scene_continuity=continuity,
                   frame_counts_interleaved=field["counts"],
                   valid_pixel_fraction=float(field["support"].mean()), reference_span=scale,
                   null_orders=null_orders, null_q99=null_q99, null_status=null_status,
                   above_all_valid_nulls=(measured > max(valid_null) if measured is not None
                                          and len(valid_null) == NULL_REPEATS else None),
                   null_median_q99=float(np.median(valid_null)) if valid_null else None,
                   gain_offset_control=control, frame_varying_affine_control=variable_control)
    arrays = dict(score=field["score"], valid=field["support"], delta_a=field["delta_a"],
                  delta_b=field["delta_b"], within_noise=field["within_noise"],
                  gain_control_score=changed["score"], gain_control_valid=changed["support"],
                  variable_affine_score=variable["score"], variable_affine_valid=variable["support"],
                  sampled_gray=gray, accepted=accepted)
    return summary, arrays


def calibrate(rows: list[dict]) -> dict:
    """Equal-source clean training calibration; no selection/excluded data."""
    clean = [r["q99_abs_change"] for r in rows if r["split"] == "train" and
             r["label"] == 0 and r["q99_abs_change"] is not None]
    training = [r["q99_abs_change"] for r in rows if r["split"] == "train" and
                r["q99_abs_change"] is not None]
    # Otherwise abstain from a calibrated comparison; don't substitute held-out labels.
    if len(clean) < 8 or not training:
        return dict(status="abstain_clean_calibration", threshold=None, display_scale=None,
                    training_clean_sources=len(clean), training_measured_sources=len(training))
    threshold = float(np.quantile(clean, .95))
    scale = max(float(np.quantile(training, .95)), threshold * 2, 1e-4)
    return dict(status="measured", threshold=threshold, display_scale=scale,
                training_clean_sources=len(clean), training_measured_sources=len(training),
                policy="95th percentile of per-source training-clean q99 absolute-change statistics; "
                       "heuristic threshold, not a guaranteed source or pixel false-positive rate")


def _panel(gray: np.ndarray) -> Image.Image:
    return Image.fromarray(np.asarray(gray, dtype=np.uint8), mode="L").convert("RGB")


def render_gallery(output: Path, rows: list[dict], calibration: dict) -> None:
    threshold, scale = calibration["threshold"], calibration["display_scale"]
    figures = output / "figures"
    figures.mkdir()
    links = []
    for row in rows:
        source = row["video_id"]
        arrays = np.load(output / "maps" / f"{source}.npz")
        score, valid = arrays["score"], arrays["valid"]
        gray = arrays["sampled_gray"]
        accepted = arrays["accepted"]
        n = len(gray)
        reference = gray[n // 2]
        canvas = Image.new("RGB", (4 * WIDTH, 4 * (HEIGHT + 23) + 158), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 4), f"{source} | {row['split']} | {row['status']} | "
                  f"accepted {row['accepted_frames']}/{n} | raw apparent-intensity change (not liquid)", fill="black")
        draw.text((4, 23), f"Interleaved early/late signed displacement minus 3*MAD; "
                  f"fixed training scale {scale}; threshold {threshold}", fill="black")
        draw.text((4, 42), "Blue=lower, red=larger apparent intensity; gray=unsupported or zero. "
                  "Frame numbers are conversion/playback indices.", fill="black")
        draw.text((4, 61), "No frame or surface is assumed dry. Motion, reflection, AGC and other changes remain rival causes.", fill="black")
        panels = [(f"frame {row['source_frame_indices'][i]} {'valid' if accepted[i] else 'rejected'}",
                   _panel(gray[i])) for i in np.rint(np.linspace(0, n - 1, 12)).astype(int)]
        if scale is not None and row["status"] == "measured":
            mag = np.clip(np.abs(score) / scale, 0, 1)
            color = np.full((*score.shape, 3), 105.0)
            color[..., 0] += np.where(score > 0, 150 * mag, -80 * mag)
            color[..., 2] += np.where(score < 0, 150 * mag, -80 * mag)
            color[..., 1] -= 50 * mag
            color = np.where(valid[..., None], color, 50)
            color = np.clip(color, 0, 255).astype(np.uint8)
            candidate = component_support(score, valid, threshold)
            overlay = np.where(candidate[..., None], 0.45 * np.asarray(_panel(reference)) + .55 * color,
                               np.asarray(_panel(reference))).astype(np.uint8)
            row.update(excess_candidate_pixel_fraction=float(candidate.mean()),
                       candidate_components=int(sum(ndi.label(candidate & (score * sign > 0))[1]
                                                    for sign in (-1, 1))))
            panels += [("Middle-frame coordinate system", _panel(reference)),
                       ("Signed change (native audit grid)", Image.fromarray(color)),
                       ("Heuristic candidate (NOT material)", Image.fromarray(overlay)),
                       ("Supported pixels (not dry)", _panel(valid.astype(np.uint8)*255))]
        else:
            row.update(excess_candidate_pixel_fraction=None, candidate_components=None)
            panels += [("Middle-frame coordinate system", _panel(reference)),
                       ("Map abstained / uncalibrated", Image.new("RGB", (WIDTH, HEIGHT), (50, 50, 50))),
                       ("No calibrated candidate", _panel(reference)),
                       ("Supported pixels (not dry)", _panel(valid.astype(np.uint8)*255))]
        for pos, (caption, panel) in enumerate(panels):
            x, y = pos % 4 * WIDTH, 88 + pos // 4 * (HEIGHT + 23)
            draw.text((x + 2, y + 2), caption, fill="black")
            canvas.paste(panel, (x, y + 23))
        # Full sampled timeline: original frame coordinates, valid registrations
        # and suspect links; this does not imply observation between samples.
        y = 88 + 4 * (HEIGHT + 23) + 4
        draw.text((4, y), "Full sampled timeline: green=registered, red=rejected, orange=suspected discontinuity link", fill="black")
        xs = np.rint(np.linspace(18, 4*WIDTH-18, n)).astype(int)
        for i, x in enumerate(xs):
            color = (30, 140, 55) if accepted[i] else (205, 35, 35)
            draw.rectangle((int(x)-5, y+20, int(x)+5, y+31), fill=color)
            if i in row["scene_continuity"]["suspected_breaks"] and i+1<n:
                draw.line((int(x), y+17, int(xs[i+1]), y+17), fill=(235, 130, 0), width=3)
        draw.text((4, y+37), f"frame {row['source_frame_indices'][0]}", fill="black")
        draw.text((4*WIDTH-120, y+37), f"frame {row['source_frame_indices'][-1]}", fill="black")
        draw.text((4, y+54), f"Longest rejected run: {row['scene_continuity']['longest_rejected_run']} | "
                  f"Sampled adjacent-pair checks: {row['scene_continuity']['checked_adjacent_pairs']}", fill="black")
        path = figures / f"{source}.png"
        canvas.save(path)
        links.append(f'<li><a href="{html.escape(path.name)}">{html.escape(source)}</a> '
                     f'{html.escape(row["split"])} / {html.escape(row["status"])}</li>')
    (figures / "index.html").write_text("<html><meta charset='utf-8'><h1>Temporal change audit, not liquid localization</h1><ul>" +
                                         "\n".join(links) + "</ul></html>\n")


def summarize(rows: list[dict], calibration: dict) -> list[dict]:
    summary = []
    for split in ("train", "selection", "source_excluded"):
        for label in (0, 1):
            group = [r for r in rows if r["split"] == split and r["label"] == label]
            measured = [r for r in group if r["status"] == "measured"]
            accepted = [r for r in measured if r.get("excess_candidate_pixel_fraction") is not None]
            summary.append(dict(split=split, label=label, sources=len(group),
                                measured=len(measured), abstained=len(group)-len(measured),
                                calibrated_count=len(accepted),
                                any_candidate=sum(r["excess_candidate_pixel_fraction"] > 0 for r in accepted),
                                above_all_nulls=sum(r["above_all_valid_nulls"] is True for r in measured),
                                complete_null_controls=sum(r["above_all_valid_nulls"] is not None for r in measured),
                                median_q99=float(np.median([r["q99_abs_change"] for r in measured]))
                                if measured else None))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("/home/olemou/videos/manifest.jsonl"))
    p.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    p.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-seconds", type=float, default=1100)
    a = p.parse_args()
    started = time.monotonic()
    if a.max_seconds <= 0:
        p.error("Positive CPU time target required")
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "maps").mkdir()
    sources = read_sources(a.manifest, a.inventory, a.split)
    settings = dict(scope="P2 full-recording apparent-intensity change audit",
                    samples=SAMPLES, seed=SEED, null_repeats=NULL_REPEATS,
                    width=WIDTH, height=HEIGHT, max_shift=MAX_SHIFT,
                    min_phase_peak=MIN_PHASE_PEAK, min_phase_ratio=MIN_PHASE_RATIO,
                    min_texture_correlation=MIN_TEXTURE_CORRELATION,
                    max_median_residual_fraction=MAX_MEDIAN_RESIDUAL_FRACTION,
                    min_frame_fraction=MIN_FRAME_FRACTION, min_overlap_fraction=MIN_OVERLAP_FRACTION,
                    mad_multiplier=MAD_MULTIPLIER, min_component_pixels=MIN_COMPONENT_PIXELS,
                    max_rejected_run=MAX_REJECTED_RUN,
                    min_pair_texture_correlation=MIN_PAIR_TEXTURE_CORRELATION,
                    max_pair_residual_fraction=MAX_PAIR_RESIDUAL_FRACTION,
                    manifest_sha256=sha256(a.manifest), inventory_sha256=sha256(a.inventory),
                    split_sha256=sha256(a.split), code_sha256=sha256(Path(__file__)),
                    commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                    command=sys.argv, host=os.uname().nodename,
                    python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                    ffmpeg_version=subprocess.check_output(["ffmpeg","-version"],text=True).splitlines()[0],
                    dirty_paths=subprocess.check_output(["git","-C",str(ROOT),"status","--short"],text=True).splitlines(),
                    allocation=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("SLURM_STEP_ID"),
                    max_seconds=a.max_seconds, source_count=len(sources),
                    affine_controls=["global y=0.7*x+0.1 on float pixels",
                                     "framewise y=g_t*x+b_t, g_t=.65+.20*(t%5)/4, b_t=.05+.07*(t%7)/6"],
                    training_updates=0, manual_annotations=0, localization_validated=False,
                    limitations=["No radiometric data/physical capture timing",
                                 "Middle frame is an alignment coordinate system, never assumed dry",
                                 "Integer translation, sampled continuity screen and affine correction cannot rule out all cuts, motion, occlusion, reflections, AGC or non-liquid thermal changes",
                                 "Interleaved subsets and time shuffle are diagnostic repeatability/null controls, not independent events/significance tests",
                                 "Static liquid is unsupported; sustained scene/moving-object changes can survive MAD; robust affine fitting can absorb widespread actual change",
                                 "All source-excluded videos historically exposed; scene/event units not certified",
                                 "Candidate maps are NOT liquid ground truth; no material-specific localization metrics"])
    (a.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    rows = []
    for position, source in enumerate(sources):
        if time.monotonic() - started >= a.max_seconds:
            (a.output / "incomplete.json").write_text(json.dumps(dict(processed=len(rows), expected=len(sources),
                                                                      reason="CPU time target"), indent=2))
            raise RuntimeError("CPU time target reached before all sources; no consolidated results")
        indices = source_indices(source["num_frames"])
        gray, command = decode_gray(Path(source["path"]), indices)
        record, arrays = analyze_source(gray, SEED + position)
        row = dict(source, **record, source_frame_indices=indices.tolist(),
                   playback_seconds=(indices / source["fps"]).tolist(), decode_command=command)
        np.savez_compressed(a.output / "maps" / f"{source['video_id']}.npz", **arrays)
        rows.append(row)
        with (a.output / "source_records.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(dict(position=position+1, n=len(sources), id=source["video_id"],
                              status=row["status"], accepted=row["accepted_frames"],
                              q99=row["q99_abs_change"])), flush=True)
    if time.monotonic() - started >= a.max_seconds:
        (a.output / "incomplete.json").write_text(json.dumps(dict(processed=len(rows), expected=len(sources),
                                                                  reason="CPU time target before gallery"), indent=2))
        raise RuntimeError("CPU time target reached before gallery; no consolidated results")
    calibration = calibrate(rows)
    render_gallery(a.output, rows, calibration)
    result = dict(settings=settings, calibration=calibration, sources=rows,
                  summaries=summarize(rows, calibration), elapsed_seconds=time.monotonic()-started)
    (a.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(calibration=calibration, summaries=result["summaries"],
                          elapsed_seconds=result["elapsed_seconds"])), flush=True)


if __name__ == "__main__":
    main()
