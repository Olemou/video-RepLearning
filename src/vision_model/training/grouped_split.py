"""Exact, deterministic group-disjoint binary source splits.

Unlike the historical pure-label source splitter, a group may contain both
labels. The caller supplies verified group identities; this function never
infers scene identity from filenames, labels, or learned representations.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
from numbers import Integral
import re
from typing import Sequence


def validate_group_partition(groups: Sequence[str], train: Sequence[int],
                             validation: Sequence[int]) -> None:
    """Fail on missing, duplicated or group-overlapping source indices."""
    indices = [*train, *validation]
    if (any(not isinstance(i, Integral) for i in indices)
            or sorted(indices) != list(range(len(groups)))):
        raise ValueError("Partitions must contain each source index exactly once")
    if {groups[i] for i in train} & {groups[i] for i in validation}:
        raise ValueError("A group crosses the training/validation boundary")


def grouped_source_split(labels: Sequence[int], groups: Sequence[str], *,
                         seed: int, validation_per_class: int | tuple[int, int],
                         existing_validation: Sequence[int] | None = None
                         ) -> tuple[list[int], list[int]]:
    """Select whole groups with exact validation class counts.

    The optional prior partition is used solely to minimize the number of
    sources whose split membership changes, without consulting measurements.
    A two-dimensional subset-sum DP is exact, including mixed-label groups.
    Equal-cost choices use a stable seed-dependent group order. Infeasible
    targets fail closed; no partial group or relaxed count is accepted.

    Inputs refer to distinct source records. The upstream caller is responsible
    for grouping all verified event/scene aliases and rejecting byte-duplicates.
    """
    if not len(labels) or len(labels) != len(groups):
        raise ValueError("Need one nonempty label and group per source")
    if any(not isinstance(y, Integral) or y not in (0, 1) for y in labels):
        raise ValueError("Labels must be binary integers")
    if any(not isinstance(group, str) or not group.strip() for group in groups):
        raise ValueError("Group IDs must be nonempty strings")
    if isinstance(validation_per_class, Integral):
        target = (int(validation_per_class),) * 2
    else:
        try:
            target = tuple(validation_per_class)
        except TypeError as exc:
            raise ValueError("Validation counts must be an integer or two class counts") from exc
    counts = (sum(y == 0 for y in labels), sum(y == 1 for y in labels))
    if (len(target) != 2 or any(not isinstance(v, Integral) for v in target)
            or any(v <= 0 or v >= n for v, n in zip(target, counts))):
        raise ValueError("Exact validation counts must leave both classes present in both splits")
    prior = [] if existing_validation is None else list(existing_validation)
    if (len(set(prior)) != len(prior)
            or any(not isinstance(i, Integral) or i < 0 or i >= len(labels) for i in prior)):
        raise ValueError("Invalid prior validation indices")
    prior_set = set(prior)
    members: dict[str, list[int]] = defaultdict(list)
    for i, group in enumerate(groups):
        members[group].append(i)
    order = sorted(members, key=lambda g: (
        hashlib.sha256(f"{seed}:{g}".encode()).digest(), g))
    # DP stores the minimal additive symmetric-difference cost and selected
    # groups for each reachable (clean, spill) histogram. The omitted constant
    # is len(prior); selecting a group of size m adds m - 2*prior_members.
    # No prior supplied => all solutions have equal cost for fixed class counts.
    states: dict[tuple[int, int], tuple[int, tuple[str, ...]]] = {
        (0, 0): (0, ())
    }
    for group in order:
        indices = members[group]
        c0 = sum(labels[i] == 0 for i in indices)
        c1 = len(indices) - c0
        delta = len(indices) - 2 * len(prior_set.intersection(indices))
        next_states = dict(states)
        for (n0, n1), (cost, chosen) in states.items():
            key = (n0 + c0, n1 + c1)
            if key[0] > target[0] or key[1] > target[1]:
                continue
            proposed = cost + delta
            if key not in next_states or proposed < next_states[key][0]:
                next_states[key] = (proposed, (*chosen, group))
        states = next_states
    if target not in states:
        raise ValueError(f"No whole-group allocation achieves validation histogram {target}")
    selected_groups = set(states[target][1])
    train = [i for i, group in enumerate(groups) if group not in selected_groups]
    val = [i for i, group in enumerate(groups) if group in selected_groups]
    validate_group_partition(groups, train, val)
    return train, val


def confirmed_cold_event_groups(ids: Sequence[str], labels: Sequence[int]) -> list[str]:
    """Current corpus: user-confirmed cold consecutive views (2,3),(4,5),...

    Clean files remain singleton groups because their scene/event identities
    are unknown. Grouping is by the confirmed event only; this is not a
    physical-scene-disjoint partition. Partners outside the supplied corpus
    retain the same group ID if they are supplied in a future allocation.
    """
    if len(ids) != len(labels) or len(set(ids)) != len(ids):
        raise ValueError("Need distinct source IDs and one label per ID")
    groups = []
    for name, label in zip(ids, labels):
        if label == 0 and name.startswith("clean_"):
            groups.append(f"clean_singleton:{name}")
        elif label == 1:
            match = re.fullmatch(r"cold_folderimage(\d+)", name, flags=re.IGNORECASE)
            if match is None or not 2 <= int(match[1]) <= 79:
                raise ValueError(f"Source outside the confirmed cold event convention: {name}")
            number = int(match[1])
            anchor = number - number % 2
            groups.append(f"cold_event:{anchor:02d}-{anchor + 1:02d}")
        else:
            raise ValueError(f"Unexpected source label/ID: {name}, {label}")
    return groups
