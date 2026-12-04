"""Cheap CPU-only tests of cohort exclusion and immutable cache publication."""
from copy import deepcopy
import json

import pytest
import torch

from evaluate_additional import fixed_cohort, save_immutable, digest, confirmed_cold_event_groups


def cohort():
    extra_events = [20, 30, 48, 50, 54, 70, 72]
    extra_ids = [f"cold_folderImage{n + k}" for n in extra_events for k in (0, 1)]
    extra_ids += [f"clean_extra{i}" for i in range(38)]
    original_cold = [f"cold_folderImage{n}" for n in range(2, 80)
                     if n // 2 * 2 not in extra_events][:40]
    orig_ids = original_cold + [f"clean_original{i}" for i in range(40)]
    orig_labels, extra_labels = [1] * 40 + [0] * 40, [1] * 14 + [0] * 38
    orig_hashes, extra_hashes = ["orig_" + x for x in orig_ids], ["extra_" + x for x in extra_ids]
    prepared = dict(ids=orig_ids, labels=torch.tensor(orig_labels), source_sha256=orig_hashes)
    grouped = dict(sources=[
        dict(id=x, label=y, source_sha256=h, group=g)
        for x, y, h, g in zip(orig_ids, orig_labels, orig_hashes,
                              confirmed_cold_event_groups(orig_ids, orig_labels))
    ])
    provenance = dict(excluded_only_query_ids=extra_ids, excluded_only_events=extra_events)
    pool = dict(sources=[dict(video_id=x, label=y, sha256=h)
                         for x, y, h in zip(extra_ids, extra_labels, extra_hashes)])
    prior = dict(sources=[
        dict(id=x, label=y, source_sha256=h, status="measured", valid_tubelets=6)
        for x, y, h in zip(extra_ids, extra_labels, extra_hashes)
    ])
    return prepared, grouped, provenance, pool, prior


def test_exact_additional_cohort():
    ids, labels, hashes, groups, _, _ = fixed_cohort(*cohort())
    assert len(ids) == len(set(hashes)) == 52
    assert sum(labels) == 14
    assert len(set(groups)) == 45


def test_reject_same_bytes_under_new_id():
    c, g, p, q, r = deepcopy(cohort())
    q["sources"][0]["sha256"] = c["source_sha256"][0]
    with pytest.raises(ValueError, match="bytes"):
        fixed_cohort(c, g, p, q, r)


def test_reject_previous_incomplete_tubelets():
    c, g, p, q, r = deepcopy(cohort())
    r["sources"][0]["valid_tubelets"] = 5
    with pytest.raises(ValueError, match="six complete tubelets"):
        fixed_cohort(c, g, p, q, r)


def test_immutable_cache_publication(tmp_path):
    output = tmp_path / "additional52.pt"
    cache = dict(pixels=torch.arange(12, dtype=torch.uint8))
    save_immutable(output, cache, {"format": "test"})
    assert torch.equal(torch.load(output, weights_only=True)["pixels"], cache["pixels"])
    sha = digest(output)
    assert json.loads(output.with_suffix(".json").read_text())["cache_sha256"] == sha
    with pytest.raises(FileExistsError):
        save_immutable(output, {"pixels": torch.zeros(12)}, {"format": "different"})
    assert digest(output) == sha
    assert sorted(p.name for p in tmp_path.iterdir()) == ["additional52.json", "additional52.pt"]
