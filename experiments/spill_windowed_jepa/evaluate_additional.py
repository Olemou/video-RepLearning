#!/usr/bin/env python3
"""Decode the fixed 52 additional sources once for all windowed-JEPA arms.

CPU-only cache preparation; no model forward, fitting, relabeling, or masks.
The additional sources exclude the original 80 source IDs/bytes and their
confirmed cold events, but are historically exposed; clean scene groups
are unknown. Directory names are acquisition handles, not measured polarity.
This script refuses to overwrite either the cache or its metadata sidecar.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch

from vision_model.data.sampling import TemporalSamplingConfig
from vision_model.data.transforms import OfficialVJEPA2Transform
from vision_model.data.video_dataset import VideoManifestDataset
from vision_model.training.grouped_split import confirmed_cold_event_groups

REPORTS = ROOT / "reports/experiments"
PREPARED = REPORTS / "experiment_81_execution_20261106/prepared/prepared.pt"
GROUPED = REPORTS / "spill_event_grouped_80_20261204/split.json"
EVENTS = REPORTS / "spill_event_provenance_20261204/results.json"
POOL = REPORTS / "spill_context_locality_20261106/source_excluded/results.json"
PRIOR = REPORTS / "spill_local_counterfactual_excluded_20261204/results.json"
MANIFEST = Path("/home/olemou/videos/manifest.jsonl")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def fixed_cohort(prepared, group_split, provenance, source_pool, prior_evaluation):
    """Validate exact IDs, byte identities, and complete seven-event cohort."""
    ids = list(provenance["excluded_only_query_ids"])
    pool_rows = source_pool["sources"]
    by_id = {r["video_id"]: r for r in pool_rows}
    if len(by_id) != len(pool_rows):
        raise ValueError("Duplicate historical pool ID")
    if len(ids) != 52 or len(set(ids)) != 52 or set(ids) & set(prepared["ids"]):
        raise ValueError("Incorrect original80 ID exclusion")
    labels = [by_id[x]["label"] for x in ids]
    hashes = [by_id[x]["sha256"] for x in ids]
    if Counter(labels) != {0: 38, 1: 14}:
        raise ValueError("Wrong additional class counts")
    if len(set(hashes)) != 52 or set(hashes) & set(prepared["source_sha256"]):
        raise ValueError("Duplicate additional bytes or original80 overlap")
    original_groups = confirmed_cold_event_groups(prepared["ids"], prepared["labels"].tolist())
    groups = confirmed_cold_event_groups(ids, labels)
    if set(groups) & set(original_groups):
        raise ValueError("Original80 event overlap")
    cold_group_counts = Counter(g for g, y in zip(groups, labels) if y == 1)
    expected_events = {f"cold_event:{n:02d}-{n + 1:02d}" for n in provenance["excluded_only_events"]}
    if (len(cold_group_counts) != 7 or set(cold_group_counts) != expected_events
            or any(count != 2 for count in cold_group_counts.values())):
        raise ValueError("Expected both views of all seven additional cold events")
    original_rows = group_split["sources"]
    if [(r["id"], r["label"], r["source_sha256"], r["group"]) for r in original_rows] != list(zip(
            prepared["ids"], prepared["labels"].tolist(), prepared["source_sha256"], original_groups)):
        raise ValueError("Pinned grouped80 source order/identity mismatch")
    prior_rows = prior_evaluation["sources"]
    if [(r["id"], r["label"], r["source_sha256"]) for r in prior_rows] != list(zip(ids, labels, hashes)):
        raise ValueError("Additional52 differs from previous measured cohort")
    if any(r["status"] != "measured" or r["valid_tubelets"] != 6 for r in prior_rows):
        raise ValueError("Previous evaluation did not observe all six complete tubelets")
    return ids, labels, hashes, groups, by_id, prior_rows


def prepare_cache(manifest: Path):
    grouped, prov, pool, prior = map(read_json, (GROUPED, EVENTS, POOL, PRIOR))
    input_paths = (PREPARED, GROUPED, EVENTS, POOL, PRIOR, manifest)
    input_hashes = {str(p.resolve()): digest(p) for p in input_paths}
    def sha(p):
        return input_hashes[str(p.resolve())]
    if sha(PREPARED) != grouped["prepared_sha256"] or sha(manifest) != grouped["manifest_sha256"]:
        raise ValueError("Prepared cache or live manifest identity changed")
    if (sha(EVENTS) != prior["source_provenance_sha256"]
            or sha(GROUPED) != prior["original_split_sha256"]
            or sha(POOL) != prov["upstream"][str(POOL.relative_to(ROOT))]):
        raise ValueError("Historical event-exclusion provenance changed")
    c = torch.load(PREPARED, map_location="cpu", weights_only=False, mmap=True)
    if c["temporal_context_policy"] != "past_only_prefix_last_tubelet_v1":
        raise ValueError("Expected past-only causal sampling preparation")
    ids, labels, hashes, groups, by_id, prior_rows = fixed_cohort(c, grouped, prov, pool, prior)
    metadata = c["metadata"]
    sampling = TemporalSamplingConfig(**metadata["sampling"])
    if sampling.clip_length != 12:
        raise ValueError("Expected original 12-frame support")
    processor_dir = Path(metadata["encoder_dir"])
    # The processor is the only pretrained component instantiated here.
    # Hash the actual JSON files, not model weights unrelated to CPU transform.
    processor_hashes = {str(p): digest(p) for p in sorted(processor_dir.glob("*.json"))}
    processor = OfficialVJEPA2Transform(str(processor_dir), preserve_field_of_view=True)
    normalization = c["normalization"]
    if any(tuple(normalization[k]) != tuple(processor.normalization[k]) for k in ("mean", "std")):
        raise ValueError("Checkpoint normalization changed")
    dataset = VideoManifestDataset(manifest, dataset_root=manifest.parent, sampling=sampling, transform=None)
    lookup = {r.video_id: i for i, r in enumerate(dataset.records)}
    mean = torch.tensor(normalization["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(normalization["std"]).view(1, 3, 1, 1)

    def decode(name: str, expected_hash: str):
        record = dataset.records[lookup[name]]
        file_sha = digest(dataset.dataset_root / record.video_path)
        if file_sha != expected_hash:
            raise ValueError(f"Video bytes changed: {name}")
        item = dataset[lookup[name]]
        frames, idx = item["video"], item["frame_indices"]
        if (abs(item["source_fps"] - record.fps) > 1e-3
                or item["num_source_frames"] != record.num_frames
                or tuple(frames.shape) != (12, 3, record.height, record.width)):
            raise ValueError(f"Decoded header changed: {name}")
        if record.width * 3 != record.height * 4:
            raise ValueError(f"Expected original 4:3 full-content geometry: {name}")
        # No padded targets are accepted. The 12 actual observations must have
        # distinct increasing source frame indices inside the video.
        valid_frame = item["temporal_valid_mask"]
        if (tuple(valid_frame.shape) != (12,) or not bool(valid_frame.all())
                or tuple(idx.shape) != (12,) or not bool((idx[1:] > idx[:-1]).all())
                or int(idx[0]) < 0 or int(idx[-1]) >= record.num_frames):
            raise ValueError(f"Incomplete observed window: {name}")
        normalized = processor(frames)
        pixels = ((normalized * std + mean) * 255).round().clamp(0, 255).byte()
        if tuple(pixels.shape) != (12, 3, 256, 256):
            raise ValueError(f"Unexpected processor output shape: {name}")
        reconstruction = (pixels.float() * (1.0 / 255) - mean) / std
        if float((reconstruction - normalized).abs().max()) > 1e-6:
            raise ValueError(f"Nonexact uint8 reconstruction: {name}")
        valid = valid_frame.reshape(6, 2).all(1)
        return pixels, idx, valid, record

    # Exact same fixed original-cache replay identities used in the earlier
    # additional52 evaluation (the old original train/selection index order).
    checks = []
    for i in (int(c["train_indices"][0]), int(c["selection_indices"][-1])):
        name = c["ids"][i]
        px, idx, valid, _ = decode(name, c["source_sha256"][i])
        error = int((px.int() - c["pixels"][i, 0].int()).abs().max())
        if error or not torch.equal(idx, c["frame_indices"][i]) or not torch.equal(valid, c["valid"][i]):
            raise RuntimeError(f"Original cache replay failed: {name}, pixel max error={error}")
        checks.append(dict(id=name, max_pixel_difference=error, frame_indices_equal=True, valid_equal=True))
    if [r["id"] for r in checks] != [r["id"] for r in prior["replay_checks"]]:
        raise ValueError("Unexpected original replay sample identities")
    pixels, frames, valid_rows, rows = [], [], [], []
    for name, label, file_sha, group, before in zip(ids, labels, hashes, groups, prior_rows):
        square, idx, valid, record = decode(name, file_sha)
        current = asdict(record)
        previous = by_id[name]
        if any(current[key] != previous[key] for key in current):
            raise ValueError(f"Manifest record drift: {name}")
        if idx.tolist() != before["frame_indices"] or int(valid.sum()) != before["valid_tubelets"]:
            raise ValueError(f"Previous additional52 sampled window differs: {name}")
        # This removes exactly and only the 32px top and bottom letterbox.
        # At fixed 4:3 aspect, all original content appears in 192x256.
        content = square[:, :, 32:224, :].contiguous()
        pixels.append(content)
        frames.append(idx)
        valid_rows.append(valid)
        row = dict(id=name, label=label, source_sha256=file_sha, group=group,
                   frame_indices=idx.tolist(), valid_tubelets=6,
                   video_path=record.video_path, source_sequence=record.source_sequence,
                   duration_seconds=record.duration_seconds, width=record.width,
                   height=record.height, playback_fps=record.fps, source_frame_count=record.num_frames)
        rows.append(row)
        print(json.dumps(row), flush=True)
    p = torch.stack(pixels)
    indices, valid = torch.stack(frames), torch.stack(valid_rows)
    if p.shape != (52, 12, 3, 192, 256) or p.dtype != torch.uint8 or indices.shape != (52, 12) or not valid.all():
        raise RuntimeError("Invalid additional52 cache output")
    code = [Path(__file__), *(ROOT / "src/vision_model/data" / filename for filename in
             ("sampling.py", "transforms.py", "video_dataset.py", "labels.py")),
            ROOT / "src/vision_model/training/grouped_split.py"]
    meta = dict(format="additional52_observed_rgb_v1", sources=rows, ids=ids,
                labels_binary_only=True, source_count=52, class_counts={"0": 38, "1": 14},
                cold_event_count=7, clean_scene_groups_known=False, historical_exposure=True,
                independent_test=False, scene_held_out=False, localization_validated=False,
                source_provenance_sha256=sha(EVENTS), original_grouped_split_sha256=sha(GROUPED),
                identity_hashes=input_hashes, processor_directory=str(processor_dir),
                processor_config_sha256=processor_hashes, normalization=normalization,
                code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
                sampling=metadata["sampling"], replay_checks=checks,
                sampling_timestamp_scope="manifest playback FPS, not measured acquisition timing",
                spatial_policy="official checkpoint normalization, whole FOV, then remove letterbox only",
                pixel_shape=list(p.shape), pixel_dtype=str(p.dtype), pixel_content_crop=[32, 224, 0, 256],
                host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"),
                step=os.environ.get("SLURM_STEP_ID"), torch_version=torch.__version__,
                command=sys.argv, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                model_forwards=0, training_updates=0, manual_annotations=0)
    cache = dict(format=meta["format"], ids=ids, pixels=p, frame_indices=indices, valid=valid,
                 labels=torch.tensor(labels, dtype=torch.long), source_sha256=hashes, group_ids=groups,
                 normalization=normalization, source_provenance=rows, metadata=meta)
    return cache, meta


def save_immutable(output: Path, cache, metadata):
    """Publish completed bytes with no-overwrite links in the same directory."""
    sidecar = output.with_suffix(".json")
    if output == sidecar:
        raise ValueError("Output must use .pt extension")
    if output.exists() or sidecar.exists():
        raise FileExistsError("Cache or metadata already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = []
    published = False
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".additional52-", delete=False) as f:
            cache_tmp = Path(f.name)
            temporary.append(cache_tmp)
            torch.save(cache, f)
            f.flush()
            os.fsync(f.fileno())
        record = dict(metadata, cache_file=str(output.resolve()), cache_sha256=digest(cache_tmp))
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".additional52-", delete=False) as f:
            json_tmp = Path(f.name)
            temporary.append(json_tmp)
            f.write((json.dumps(record, indent=2, allow_nan=False) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
        # Hard-link publication fails if the destination exists; never update
        # historical output, even if two invocations run concurrently.
        os.link(cache_tmp, output)
        published = True
        os.link(json_tmp, sidecar)
    except BaseException:
        if published:
            output.unlink()
        raise
    finally:
        for p in temporary:
            p.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    if args.output.suffix != ".pt":
        parser.error("--output must be a .pt path")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError("Cache or metadata already exists")
    if any(int(os.environ.get(key, "1")) != 1 for key in ("SLURM_NTASKS", "WORLD_SIZE")):
        raise RuntimeError("Single CPU process required")
    torch.set_num_threads(4)
    cache, metadata = prepare_cache(args.manifest)
    save_immutable(args.output, cache, metadata)


if __name__ == "__main__":
    main()
