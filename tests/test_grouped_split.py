import itertools

import pytest

from vision_model.training.grouped_split import (
    confirmed_cold_event_groups,
    grouped_source_split,
    validate_group_partition,
)


def test_mixed_label_group_can_be_selected_whole():
    labels = [0, 1, 0, 1, 0, 1]
    groups = ["wet_dry_scene", "wet_dry_scene", "other", "other", "dry", "wet"]
    train, val = grouped_source_split(
        labels, groups, seed=239, validation_per_class=1,
        existing_validation=[0, 1],
    )
    assert val == [0, 1]
    assert train == [2, 3, 4, 5]
    validate_group_partition(groups, train, val)


def test_exact_allocator_minimizes_changed_membership_against_exhaustive_search():
    labels = [0, 1, 1, 0, 0, 1, 1, 0]
    groups = ["a", "a", "b", "c", "c", "d", "e", "f"]
    old = {0, 2, 3, 5}  # two clean and two positive, but groups a/c are split
    train, val = grouped_source_split(
        labels, groups, seed=239, validation_per_class=(2, 2),
        existing_validation=sorted(old),
    )
    candidates = []
    names = sorted(set(groups))
    for include in itertools.product([False, True], repeat=len(names)):
        selected = {i for i, g in enumerate(groups) if include[names.index(g)]}
        if tuple(sum(labels[i] == c for i in selected) for c in (0, 1)) == (2, 2):
            candidates.append(len(selected.symmetric_difference(old)))
    assert len(set(val).symmetric_difference(old)) == min(candidates)
    validate_group_partition(groups, train, val)


def test_seeded_tie_break_invariant_to_record_order():
    labels = [0, 1] * 6
    groups = [f"pair_{i // 2}" for i in range(12)]
    _, val = grouped_source_split(labels, groups, seed=7, validation_per_class=2)
    again = grouped_source_split(labels, groups, seed=7, validation_per_class=2)
    assert again[1] == val
    _, reversed_val = grouped_source_split(
        labels[::-1], groups[::-1], seed=7, validation_per_class=2,
    )
    assert {groups[i] for i in val} == {groups[::-1][i] for i in reversed_val}


def test_infeasible_exact_histogram_never_splits_a_group():
    labels = [0, 0, 1, 1, 0, 0, 1, 1]
    groups = ["a", "a", "b", "b", "c", "c", "d", "d"]
    with pytest.raises(ValueError, match="No whole-group allocation"):
        grouped_source_split(labels, groups, seed=239, validation_per_class=1)


@pytest.mark.parametrize("train,val,match", [
    ([0, 2], [1, 3], "crosses"),
    ([0, 1], [1, 3], "exactly once"),
    ([0, 1], [2], "exactly once"),
])
def test_partition_guard(train, val, match):
    with pytest.raises(ValueError, match=match):
        validate_group_partition(["a", "a", "b", "b"], train, val)


def test_confirmed_event_mapping_handles_case_and_absent_partners():
    ids = [
        "cold_folderImage2", "cold_folderImage3", "cold_folderimage38",
        "cold_folderImage39", "cold_folderImage76", "clean_folderImage81",
        "clean_videoFrame54",
    ]
    groups = confirmed_cold_event_groups(ids, [1, 1, 1, 1, 1, 0, 0])
    assert groups[0] == groups[1] == "cold_event:02-03"
    assert groups[2] == groups[3] == "cold_event:38-39"
    assert groups[4] == "cold_event:76-77"
    assert groups[5] != groups[6]
    assert groups[5].startswith("clean_singleton:")


def test_bad_ids_and_labels_are_rejected():
    with pytest.raises(ValueError, match="distinct source IDs"):
        confirmed_cold_event_groups(["cold_folderImage2"] * 2, [1, 1])
    with pytest.raises(ValueError, match="outside"):
        confirmed_cold_event_groups(["cold_folderImage80"], [1])
    with pytest.raises(ValueError, match="label/ID"):
        confirmed_cold_event_groups(["cold_folderImage2"], [0])
    with pytest.raises(ValueError, match="binary"):
        grouped_source_split([0, 1, 0, 2], ["a", "b", "c", "d"],
                             seed=1, validation_per_class=1)
