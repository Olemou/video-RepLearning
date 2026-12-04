#!/usr/bin/env python3
"""Matched frozen four-loss baselines with user-confirmed cold event groups.

Reads the existing Experiment81 preparation without editing or re-encoding it.
The only intended changes vs the frozen Experiment81 protocol are the minimal
group-disjoint membership repair and the paired absolute/elapsed-clock arms.
Single allocated H100, cached teachers, 100 full-batch updates per arm.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from diagnose_spill_representation import recognition
from prepare_experiment81 import digest
from report_experiment81 import font, panel, tsne
from train_experiment81 import digest_tensor_state
from train_trajectory import select_training_views
from vision_model.training.grouped_split import (
    confirmed_cold_event_groups, grouped_source_split, validate_group_partition,
)
from vision_model.training.relative_clock import trajectory_model_for_clock
from vision_model.training.trajectory import trajectory_loss

EXPERIMENT = ROOT / "reports/experiments/experiment_81_execution_20261106"
ORIGINAL_SPLIT = ROOT / "reports/experiments/trajectory_80_sources_real_ddp_all_losses_20261021/training/report.json"
DEFAULT_OUTPUT = ROOT / "reports/experiments/spill_event_grouped_80_20261204"
SEED, UPDATES, CURRICULUM, LR = 239, 100, 20, 1e-3
POLICIES = ("absolute", "relative_prefix")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def cpu_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def group_overlap(groups, train, val):
    return sorted({groups[i] for i in train} & {groups[i] for i in val})


def split_summary(groups, labels, indices):
    return dict(sources=len(indices), source_class_counts=dict(Counter(labels[i] for i in indices)),
                group_count=len({groups[i] for i in indices}),
                class_group_counts={c: len({groups[i] for i in indices if labels[i] == c}) for c in (0, 1)})


def prepare_grouped_data(prepared, manifest):
    # Preparation is pinned to the earlier frozen comparable arm, not whichever
    # arbitrary future file happens to have the expected tensor shape.
    prepared_sha256 = digest(prepared)
    old_settings = json.loads((EXPERIMENT / "frozen/settings.json").read_text())
    if prepared_sha256 != old_settings["prepared_sha256"]:
        raise ValueError("Prepared file differs from the original matched frozen arm")
    c = torch.load(prepared, map_location="cpu", weights_only=False, mmap=True)
    if c["temporal_context_policy"] != "past_only_prefix_last_tubelet_v1":
        raise ValueError("Expected causal prefix teachers")
    ids, labels, hashes = c["ids"], c["labels"].tolist(), c["source_sha256"]
    if (len(ids) != 80 or len(set(ids)) != 80 or len(set(hashes)) != 80
            or Counter(labels) != {0: 40, 1: 40} or len(hashes) != 80
            or len(c["categories"]) != 80
            or c["teacher"].shape != (80, 10, 6, 1024) or c["teacher"].dtype != torch.float32
            or not c["valid"].all() or c["valid"].shape != (80, 6)
            or c["timestamps"].shape != (80, 6)):
        raise ValueError("Unexpected prepared source/view bank identity or support")
    if not torch.isfinite(c["teacher"]).all() or not torch.isfinite(c["timestamps"]).all():
        raise ValueError("Non-finite teacher or timestamp")
    if digest(ORIGINAL_SPLIT) != c["metadata"]["split_sha256"]:
        raise ValueError("Original split provenance mismatch")
    prior = json.loads(ORIGINAL_SPLIT.read_text())
    old_train, old_val = c["train_indices"].tolist(), c["selection_indices"].tolist()
    if (sorted(old_train + old_val) != list(range(80))
            or {ids[i] for i in old_train} != set(prior["train_source_ids"])
            or {ids[i] for i in old_val} != set(prior["validation_source_ids"])):
        raise ValueError("Prepared indices and recorded original split differ")
    # Check the live source files used by this immutable teacher cache. This is
    # a byte identity check, not model-dependent data selection.
    records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    by_id = {row["video_id"]: row for row in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate manifest IDs")
    for source_id, label, sha, category in zip(ids, labels, hashes, c["categories"]):
        row = by_id[source_id]
        if (row["label"] != label or row["category"] != category
                or digest(manifest.parent / row["video_path"]) != sha):
            raise ValueError(f"Changed manifest label or video bytes: {source_id}")
    groups = confirmed_cold_event_groups(ids, labels)
    train, val = grouped_source_split(labels, groups, seed=SEED, validation_per_class=8,
                                      existing_validation=old_val)
    validate_group_partition(groups, train, val)
    if len(train) != 64 or len(val) != 16:
        raise RuntimeError("Expected exact 64/16 source allocation")
    moved = sorted(set(old_val) ^ set(val))
    # Pair grouping is confirmed for cold events only. This cannot certify a
    # scene-disjoint split, or erase exposure to earlier experiments.
    split = dict(
        scope="80-source development experiment; event-disjoint for confirmed cold pairs, clean singletons",
        confirmed_cold_pair_rule="(2,3), (4,5), ... (78,79), confirmed by researcher",
        clean_scene_identity="unknown",
        independent_scene_test=False, independent_final_test=False,
        objective="minimize changed split memberships subject to whole groups and exactly 8 label-0/8 label-1 selection sources",
        seed=SEED, old_train_ids=[ids[i] for i in old_train],
        old_selection_ids=[ids[i] for i in old_val],
        train_ids=[ids[i] for i in train], selection_ids=[ids[i] for i in val],
        old_overlap_groups=group_overlap(groups, old_train, old_val),
        new_overlap_groups=group_overlap(groups, train, val),
        changed_source_count=len(moved), changed_source_ids=[ids[i] for i in moved],
        old_train_summary=split_summary(groups, labels, old_train),
        old_selection_summary=split_summary(groups, labels, old_val),
        train_summary=split_summary(groups, labels, train),
        selection_summary=split_summary(groups, labels, val),
        sources=[dict(id=source_id, label=label, source_sha256=sha, group=group,
                      old_split="selection" if i in old_val else "train",
                      split="selection" if i in val else "train")
                 for i, (source_id, label, sha, group) in enumerate(zip(ids, labels, hashes, groups))],
        prepared_sha256=prepared_sha256, manifest_sha256=digest(manifest),
        original_split_sha256=digest(ORIGINAL_SPLIT),
        historical_frozen_initial_hash=old_settings["initial_trajectory_sha256"],
    )
    return c, split, torch.tensor(train, dtype=torch.long), torch.tensor(val, dtype=torch.long)


def fitted_prototypes(features, labels, train):
    z = F.normalize(features.float(), dim=-1)
    return torch.stack([F.normalize(z[train][labels[train] == i].mean(0), dim=0) for i in (0, 1)])


def recognition_results(features, labels, train, val, groups):
    results = {}
    proto = fitted_prototypes(features, labels, train)
    for name, idx in (("train", train), ("selection", val)):
        m = recognition(features, labels, train, idx, exclude_self=(name == "train"), prototypes=proto)
        correct = [p == int(labels[i]) for p, i in zip(m["predictions"], idx)]
        signed = [p * (2 * int(labels[i]) - 1) for p, i in zip(m["spill_minus_clean_cosine"], idx)]
        cold_groups = {groups[int(i)] for i in idx if int(labels[i]) == 1}
        m.update(mean_correct_class_margin=sum(signed) / len(signed),
                 correct_count=sum(correct),
                 cold_event_count=len(cold_groups),
                 cold_events_all_members_correct=sum(
                     all(ok for i, ok in zip(idx, correct) if groups[int(i)] == group)
                     for group in cold_groups))
        results[name] = m
    return results, proto


def pixel_baseline(c, train, val):
    """Training-only one-scalar nearest-centroid baseline (no encoder fitting)."""
    scalar = torch.tensor([float(rgb.float().mean()) for rgb in c["rgb"]])
    labels = c["labels"]
    centers = torch.stack([scalar[train][labels[train] == i].mean() for i in (0, 1)])
    scores = -(scalar[:, None] - centers[None]).abs()
    margin = (scores[:, 1] - scores[:, 0]).numpy()
    preds = scores.argmax(1).numpy()
    results = {}
    for name, idx in (("train", train), ("selection", val)):
        truth, qq = labels[idx].numpy(), idx.numpy()
        results[name] = dict(n=len(idx), accuracy=float(accuracy_score(truth, preds[qq])),
                             roc_auc=float(roc_auc_score(truth, margin[qq])),
                             average_precision=float(average_precision_score(truth, margin[qq])),
                             predictions=preds[qq].tolist(), spill_minus_clean_distance_score=margin[qq].tolist())
    return dict(method="mean decoded RGB uint8 across the 12 sampled frames; nearest training class mean",
                values=scalar.tolist(), training_class_means=centers.tolist(), **results)


def provenance(output, args, prepared_sha):
    sources = (
        "scripts/train_grouped_trajectory.py", "scripts/train_trajectory.py",
        "scripts/train_experiment81.py", "scripts/prepare_experiment81.py",
        "scripts/diagnose_spill_representation.py", "scripts/report_experiment81.py",
        "src/vision_model/training/grouped_split.py",
        "src/vision_model/training/trajectory.py", "src/vision_model/training/relative_clock.py",
        "src/vision_model/training/vico.py",
    )
    records = {}
    for name in sources:
        p = output / "source_snapshot" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        blob = (ROOT / name).read_bytes()
        p.write_bytes(blob)
        records[name] = hashlib.sha256(blob).hexdigest()
    return dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                command=sys.argv, cwd=str(Path.cwd()), prepared_file=str(args.prepared.resolve()),
                prepared_sha256=prepared_sha,
                git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                git_status=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
                code_sha256=records, torch_version=torch.__version__,
                cuda_version=torch.version.cuda, host=socket.gethostname(),
                job_id=os.environ.get("SLURM_JOB_ID"), step_id=os.environ.get("SLURM_STEP_ID"),
                visible_gpus=os.environ.get("CUDA_VISIBLE_DEVICES"), gpu=torch.cuda.get_device_name(0),
                manual_annotations=0, mil=False, decoder=False)


def train_arm(output, policy, c, train, val, split, deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Approved grouped-baseline wall-time budget exhausted")
    output.mkdir()
    groups, labels = [r["group"] for r in split["sources"]], c["labels"]
    # Match Experiment81's initialization call immediately before constructing
    # the adapter. Both clock policies have identical parameter names/shapes.
    torch.manual_seed(SEED)
    device = torch.device("cuda:0")
    model = trajectory_model_for_clock(c["teacher"].shape[-1], policy).to(device)
    initial_hash = digest_tensor_state(model.state_dict())
    if initial_hash != split["historical_frozen_initial_hash"]:
        raise RuntimeError("Current initialization differs from the historical frozen control")
    teacher, valid, times, y = (c[k].to(device) for k in ("teacher", "valid", "timestamps", "labels"))
    optimizer_new = lambda: torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0., eps=1e-12)
    optimizer = optimizer_new()
    settings = dict(mode="frozen", seed=SEED, clock_policy=policy, trajectory_lr=LR,
                    world_size=1, chunk_sources=2, activation_checkpointing=False,
                    precision="FP32 trajectory; immutable FP32 pooled teacher; float64 ViCo",
                    objective="ViCo_episode + 0.1 align + 1.0 predict + 0.1 keep",
                    curriculum_updates=CURRICULUM, optimizer_reset_before_update=21,
                    optimizer="AdamW", weight_decay=0., eps=1e-12, grad_clip=5.,
                    prepared_sha256=split["prepared_sha256"], teacher_metadata=c["metadata"],
                    normalization=c["normalization"], view_bank_count=10,
                    source_count=80, train_source_count=64, selection_source_count=16,
                    train_rank_counts=[64], eval_rank_counts=[80], initial_trajectory_sha256=initial_hash,
                    split_sha256=digest(output.parent / "split.json"),
                    train_source_ids=split["train_ids"], selection_source_ids=split["selection_ids"],
                    independent_scene_test=False, independent_final_test=False,
                    manual_annotations=0, mil=False, decoder=False,
                    prototype_scope="identity-view train only; source-weighted objective unchanged; train prototypes include query",
                    localization_validated=False)
    write_json(output / "settings.json", settings)

    @torch.no_grad()
    def evaluate(update):
        model.eval()
        row = dict(update=update)
        embeddings = torch.empty(80, 2, 128)
        for name, idx in (("train", train), ("selection", val)):
            _, details, result = trajectory_loss(
                model, teacher[idx, :2], valid[idx], times[idx], y[idx],
                epoch=CURRICULUM, curriculum_epochs=CURRICULUM,
            )
            row[name] = {k: float(v) for k, v in details.items()}
            embeddings[idx] = result["embedding"].reshape(len(idx), 2, -1).cpu()
        scores, prototypes = recognition_results(embeddings[:, 0], labels, train, val, groups)
        for name in scores:
            row[name].update(scores[name])
        reps = dict(ids=c["ids"], labels=labels, train_indices=train, selection_indices=val,
                    group_ids=groups, source_sha256=c["source_sha256"], embeddings=embeddings,
                    features=c["teacher"][:, :2].clone(), valid=c["valid"], timestamps=c["timestamps"],
                    frame_indices=c["frame_indices"], prototypes=prototypes,
                    split_sha256=settings["split_sha256"], clock_policy=policy)
        return row, reps

    history = []
    exposures = torch.zeros(80, 10, dtype=torch.long)
    start = time.monotonic()
    first, reps = evaluate(0)
    history.append(first)
    torch.save(reps, output / "initial_representations.pt")
    for update in range(1, UPDATES + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError("Approved grouped-baseline wall-time budget exhausted")
        model.train()
        if update == 21:
            optimizer = optimizer_new()
        selected, view_ids = select_training_views(c["teacher"], seed=SEED, epoch=update)
        # View choices are generated for all 80 original rows exactly as before;
        # only the repaired 64 training rows reach the optimizer.
        optimizer.zero_grad(set_to_none=True)
        loss, metrics, _ = trajectory_loss(
            model, selected[train].to(device), valid[train], times[train], y[train],
            epoch=update, curriculum_epochs=CURRICULUM,
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        exposures[train[:, None], view_ids[train]] += 1
        row, reps = evaluate(update)
        row.update(batch_training={k: float(v.detach()) for k, v in metrics.items()},
                   gradient_norm_before_clipping=float(norm), source_exposures_this_update=len(train),
                   elapsed_seconds=time.monotonic() - start)
        history.append(row)
        if update == 1 or update % 10 == 0 or update == UPDATES:
            write_json(output / "history.json", history)
            print(json.dumps(dict(clock_policy=policy, update=update,
                                  training_total=row["train"]["total_loss"],
                                  selection_total=row["selection"]["total_loss"],
                                  selection_accuracy=row["selection"]["accuracy"])), flush=True)
    if not exposures[train].sum(1).eq(2 * UPDATES).all() or exposures[val].any():
        raise RuntimeError("Incorrect train/selection exposure accounting")
    torch.save(dict(format="event_grouped_trajectory_v1", trajectory=cpu_state(model), encoder=None,
                    optimizer=optimizer.state_dict(), optimizer_updates=UPDATES, settings=settings,
                    history=history, view_exposures=exposures, split_sha256=settings["split_sha256"]),
               output / "checkpoint.pt")
    torch.save(reps, output / "representations.pt")
    torch.save(dict(prototypes=reps["prototypes"], train_source_ids=split["train_ids"],
                    split_sha256=settings["split_sha256"]), output / "train_prototypes.pt")
    write_json(output / "history.json", history)
    write_json(output / "completed.json", dict(optimizer_updates=UPDATES,
                seconds=time.monotonic() - start, checkpoint_sha256=digest(output / "checkpoint.pt"),
                selection_trainable_exposures=0, localization_validated=False))
    return history, reps, initial_hash


def save_figures(output, histories):
    keys = (
        ("total_loss", "Four-loss total", 1), ("semantic_loss", "Episode ViCo", 1),
        ("alignment_loss", "Weighted alignment (0.1)", .1), ("prediction_loss", "Future prediction", 1),
        ("retention_loss", "Weighted retention (0.1)", .1), ("persistence_loss", "Frozen persistence", 1),
    )
    canvas = Image.new("RGB", (1800, 1230), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 12), "Event-grouped frozen trajectories | fixed final-curriculum evaluation | development only",
              fill="black", font=font(19))
    columns = ["policy", "split", "update", *(key for key, _, _ in keys), "accuracy"]
    with (output / "loss_history.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for policy, history in histories.items():
            for row in history:
                for name in ("train", "selection"):
                    writer.writerow(dict(policy=policy, split=name, update=row["update"],
                                         **{key: row[name][key] for key in columns[3:]}))
    for j, (key, title, weight) in enumerate(keys):
        series = [(f"{policy} {name}", [(r["update"], weight * r[name][key]) for r in histories[policy]])
                  for policy in POLICIES for name in ("train", "selection")]
        x, y = 20 + j % 2 * 900, 55 + j // 2 * 390
        panel(draw, (x, y, x + 860, y + 375), series, title)
    canvas.save(output / "loss_curves.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, default=EXPERIMENT / "prepared/prepared.pt")
    p.add_argument("--manifest", type=Path, default=Path("/home/olemou/videos/manifest.jsonl"))
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--wall-limit-seconds", type=int, default=600)
    args = p.parse_args()
    if not 1 <= args.wall_limit_seconds <= 600:
        p.error("Approved maximum wall-time budget is 600 seconds")
    if args.output.exists():
        raise FileExistsError(args.output)
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or "H100" not in torch.cuda.get_device_name(0)
            or not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID")
            or any(int(os.environ.get(key, "1")) != 1 for key in ("WORLD_SIZE", "SLURM_NTASKS"))):
        raise RuntimeError("Use the approved single-H100 Slurm step, one process only")
    torch.set_num_threads(4)
    deadline = time.monotonic() + args.wall_limit_seconds
    c, split, train, val = prepare_grouped_data(args.prepared, args.manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "split.json", split)
    write_json(args.output / "provenance.json", provenance(args.output, args, split["prepared_sha256"]))
    raw = F.normalize((c["teacher"][:, 0] * c["valid"][..., None]).sum(1)
                      / c["valid"].sum(1, keepdim=True), dim=-1)
    scores, proto = recognition_results(raw, c["labels"], train, val,
                                        [r["group"] for r in split["sources"]])
    write_json(args.output / "no_training_baselines.json",
               dict(frozen_teacher_mean=scores, pixel_mean=pixel_baseline(c, train, val),
                    train_only_prototypes=True))
    torch.save(dict(embeddings=raw, prototypes=proto, train_indices=train,
                    selection_indices=val, ids=c["ids"]), args.output / "raw_teacher_baseline.pt")
    histories, results, init_hashes = {}, {}, {}
    for policy in POLICIES:
        history, reps, initial_hash = train_arm(args.output / policy, policy, c, train, val, split, deadline)
        histories[policy], results[policy], init_hashes[policy] = history, history[-1], initial_hash
        tsne(args.output / f"tsne_{policy}.png", reps,
             title=f"Grouped frozen trajectory | {policy} | development embeddings")
    if len(set(init_hashes.values())) != 1:
        raise RuntimeError("Matched arms have unequal initial parameter states")
    save_figures(args.output, histories)
    write_json(args.output / "report.json", dict(
        scope="cold event-disjoint development recognition, not scene-held-out or localization",
        objective="Original four-loss trajectory unchanged", independent_scene_test=False,
        independent_final_test=False, localization_validated=False,
        paired_clock_initial_hashes=init_hashes, split_sha256=digest(args.output / "split.json"),
        changed_source_ids=split["changed_source_ids"], old_overlap_groups=split["old_overlap_groups"],
        new_overlap_groups=split["new_overlap_groups"], final_results=results,
        optimizer_updates_per_arm=UPDATES, source_exposures_per_arm=64 * UPDATES,
        views_per_source_update=2, no_training_baselines="no_training_baselines.json",
        code_and_hardware="provenance.json",
    ))


if __name__ == "__main__":
    main()
