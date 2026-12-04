"""Synthetic measurement controls only: no model or real liquid truth."""
import numpy as np
from scipy import ndimage as ndi

from scripts.audit_temporal_change_spill import (
    align_frames, calibrate, change_field, component_support, phase_shift,
    source_indices, compare_gain_control, screen_scene_continuity, frame_varying_affine, measure,
)


def texture():
    rng = np.random.default_rng(19)
    x = ndi.gaussian_filter(rng.random((72, 96)), 1)
    return (.25 + .5 * x).astype(np.float32)


def synthetic_frames():
    # A known localized intensity-change field, not a manual spill mask.
    ref = texture()
    rows = []
    for i in range(16):
        x = ref.copy()
        if i >= 8:
            x[27:43, 30:46] -= .08
        rows.append(x)
    return np.stack(rows)


def test_registered_translation_and_nonwrapping_support():
    ref = texture()
    moving = ndi.shift(ref, (3, -4), order=0, mode="nearest", prefilter=False)
    shift, quality = phase_shift(ref, moving)
    assert shift == (-3, 4)
    assert quality["phase_pass"]
    frames = np.stack([moving, ref, ref, moving, ref, moving, ref, moving])
    aligned, accepted, records, _ = align_frames(frames)
    # Mid-frame is unchanged, for this synthetic test only.
    assert accepted.all()
    assert records[0]["shift_yx"] == [-3, 4]
    assert np.isnan(aligned[0, -1]).all()  # No circular border fill.
    assert np.nanmax(np.abs(aligned[0] - aligned[1])) < 1e-5


def test_replicated_change_and_shuffled_order():
    frames = synthetic_frames()
    aligned, accepted, _, scale = align_frames(frames)
    field = change_field(aligned, accepted, scale)
    assert field["status"] == "measured"
    region = np.zeros(frames.shape[1:], dtype=bool)
    region[27:43, 30:46] = True
    mask = field["support"]
    assert np.median(field["score"][region]) < -.1
    assert np.quantile(np.abs(field["score"][mask & ~region]), .99) < .01
    # Each temporal subset has two early and two late frames: no systematic change.
    mixed = np.array([0, 8, 1, 9, 10, 2, 11, 3, 4, 12, 5, 13, 14, 6, 15, 7])
    null = change_field(aligned, accepted, scale, mixed)
    assert null["status"] == "measured"
    assert np.max(np.abs(null["score"])) < .01


def test_clipping_free_global_affine_invariance():
    frames = synthetic_frames()
    aligned, accepted, records, scale = align_frames(frames)
    first = change_field(aligned, accepted, scale)
    aligned, accepted, records2, scale = align_frames(.7 * frames + .1)
    second = change_field(aligned, accepted, scale)
    check = compare_gain_control(first, second, records, records2)
    assert check["status_equal"] and check["frame_acceptance_equal"]
    assert check["accepted_shift_equal"]
    assert check["support_agreement"] == 1
    assert check["mean_absolute_score_change"] < 1e-4


def test_no_temporal_or_texture_support_abstains():
    frames = np.ones((16, 72, 96), dtype=np.float32) * .5
    aligned, accepted, _, scale = align_frames(frames)
    assert not accepted.any()
    assert change_field(aligned, accepted, scale)["status"].startswith("abstain")
    frames = synthetic_frames()
    aligned, accepted, _, scale = align_frames(frames)
    aligned[0:8] = np.nan
    accepted[0:8] = False
    assert change_field(aligned, accepted, scale)["status"] == "abstain_temporal_support"


def test_train_only_calibration_and_signed_components():
    rows = [dict(label=0, split="train", q99_abs_change=.1+i*.01) for i in range(10)]
    rows += [dict(label=1, split="train", q99_abs_change=.3)]
    first = calibrate(rows)
    second = calibrate(rows + [dict(label=0, split="selection", q99_abs_change=99.),
                               dict(label=0, split="source_excluded", q99_abs_change=100.)])
    assert first == second
    assert first["status"] == "measured"
    score = np.zeros((24, 24))
    score[2:6, 2:6] = .7
    score[12:16, 12:16] = -.7
    score[20, 20] = .9
    mask = component_support(score, np.ones(score.shape, dtype=bool), .5)
    assert mask.sum() == 32 and not mask[20, 20]


def test_uniform_distinct_sample_indices():
    ix = source_indices(95, 36)
    assert len(ix) == len(np.unique(ix)) == 36
    assert ix[0] == 0 and ix[-1] == 94

def test_time_varying_rendering_and_continuity_gap():
    frames = synthetic_frames()
    rendered = np.stack([f*(.7+.2*(i%3)/2) + .1*(i%2) for i,f in enumerate(frames)])
    aligned, accepted, _, scale = align_frames(rendered)
    result = change_field(aligned, accepted, scale)
    assert result["status"] == "measured"
    assert np.median(result["score"][27:43,30:46]) < -.1
    assert screen_scene_continuity(aligned,accepted,scale)["passed"]
    accepted[3:6] = False
    aligned[3:6] = np.nan
    check = screen_scene_continuity(aligned,accepted,scale)
    assert not check["passed"] and check["longest_rejected_run"] == 3

def test_frame_varying_affine_control_invariance():
    frames = synthetic_frames()
    rendered, gain, offset = frame_varying_affine(frames)
    assert np.all((rendered >= 0) & (rendered <= 1))
    first, _, _, records, _, _ = measure(frames)
    second, _, _, records2, _, _ = measure(rendered)
    check = compare_gain_control(first, second, records, records2)
    assert check["status_equal"]
    assert check["frame_acceptance_equal"]
    assert check["accepted_shift_equal"]
    assert check["support_agreement"] == 1
    assert check["mean_absolute_score_change"] < 1e-4


def test_source_and_gallery_json_serialization(tmp_path):
    from scripts.audit_temporal_change_spill import analyze_source, render_gallery, summarize
    import json
    from PIL import Image
    # Use only a synthetic sequence and a temporary output to exercise output
    # code, not the real corpus or any saved report directory.
    small = (synthetic_frames() * 255).round().astype(np.uint8)
    frames = np.stack([np.array(Image.fromarray(f).resize((256, 192)))
                       for f in small])
    row, arrays = analyze_source(frames, 239)
    row.update(video_id="synthetic", split="train", label=0,
               source_frame_indices=list(range(len(frames))))
    json.dumps(row, allow_nan=False)
    maps = tmp_path / "maps"; maps.mkdir()
    np.savez_compressed(maps / "synthetic.npz", **arrays)
    calibration = dict(threshold=.1, display_scale=.2)
    render_gallery(tmp_path, [row], calibration)
    assert (tmp_path / "figures/synthetic.png").is_file()
    assert (tmp_path / "figures/index.html").is_file()
    json.dumps(summarize([row], calibration), allow_nan=False)
