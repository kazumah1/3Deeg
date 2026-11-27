"""Frozen, test-safe conditioning-control and paired-analysis utilities."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np


def category(label: str) -> str:
    return label.split("_", 1)[1].rsplit("_", 1)[0]


def variant(label: str) -> str:
    return label.rsplit("_", 1)[1]


def donor_maps(labels: list[str] | tuple[str, ...], seed: int) -> dict[str, dict[str, str]]:
    """Pair 08/09 within category; deterministically derange categories for cross-category donors."""
    labels = tuple(map(str, labels)); groups = {}
    for label in labels: groups.setdefault(category(label), []).append(label)
    if any(len(items) != 2 for items in groups.values()): raise ValueError("Expected exactly two held-out variants per category")
    same = {item: next(other for other in items if other != item) for items in groups.values() for item in items}
    cats = sorted(groups); rng = np.random.default_rng(seed); order = rng.permutation(len(cats))
    # A cyclic category shift is a true derangement and preserves category-pair dependence.
    shift = next(k for k in range(1, len(cats)) if not np.any(order == np.roll(order, k)))
    donor_category = {cats[order[i]]: cats[order[(i + shift) % len(cats)]] for i in range(len(cats))}
    cross = {label: groups[donor_category[category(label)]][int(variant(label)) % 2] for label in labels}
    if any(category(key) == category(value) for key, value in cross.items()): raise AssertionError("cross-category donor failure")
    return {"same_category": same, "cross_category": cross}


def donor_rows(maps: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    return [{"condition": condition, "recipient_id": recipient, "donor_id": donor,
             "recipient_category": category(recipient), "donor_category": category(donor),
             "recipient_variant": variant(recipient), "donor_variant": variant(donor)}
            for condition, mapping in maps.items() for recipient, donor in mapping.items()]


def paired_category_bootstrap(labels, correct, swapped, *, seed: int, draws: int = 10000) -> dict[str, float]:
    labels = np.asarray(labels); delta = np.asarray(swapped) - np.asarray(correct)
    cats = np.array(sorted({category(x) for x in labels})); per_category = np.array([delta[np.array([category(x) == cat for x in labels])].mean() for cat in cats])
    rng = np.random.default_rng(seed); samples = per_category[rng.integers(0, len(cats), (draws, len(cats)))].mean(1)
    return {"mean_swapped_minus_correct": float(per_category.mean()), "ci95_low": float(np.quantile(samples, .025)),
            "ci95_high": float(np.quantile(samples, .975)), "unit": "category", "categories": int(len(cats)), "draws": draws}


def write_donors(path: Path, maps):
    rows = donor_rows(maps)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
