"""``tools/run_all.py --split-seed / --vary-split``: the train/test split can follow the seed."""

from __future__ import annotations

import argparse
import inspect

import numpy as np
import pytest
from tools.run_all import _split_seed_for

from harness.datasets import DATASET_REGISTRY, load_dataset


def _args(seed: int = 0, split_seed: int | None = None, vary_split: bool = False):
    return argparse.Namespace(seed=seed, split_seed=split_seed, vary_split=vary_split)


def test_default_keeps_the_loader_split() -> None:
    assert _split_seed_for("diabetes", _args(seed=3)) is None


def test_vary_split_follows_the_seed_and_split_seed_wins() -> None:
    assert "seed" in inspect.signature(DATASET_REGISTRY["diabetes"].loader).parameters
    assert _split_seed_for("diabetes", _args(seed=3, vary_split=True)) == 3
    assert _split_seed_for("diabetes", _args(seed=3, split_seed=7, vary_split=True)) == 7


def test_suite_generated_designs_are_left_alone() -> None:
    assert "plr_cubic" not in DATASET_REGISTRY
    assert _split_seed_for("plr_cubic", _args(seed=3, vary_split=True)) is None


def test_loader_without_a_seed_parameter_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    info = DATASET_REGISTRY["diabetes"]
    monkeypatch.setitem(
        DATASET_REGISTRY, "fixed_split", type(info)(**{**vars(info), "loader": lambda: {}})
    )
    assert _split_seed_for("fixed_split", _args(seed=3, vary_split=True)) is None


def test_split_seed_changes_the_test_rows() -> None:
    a = load_dataset("diabetes", seed=0)
    b = load_dataset("diabetes", seed=1)
    again = load_dataset("diabetes", seed=0)
    assert a["X_test"].shape == b["X_test"].shape
    assert not np.array_equal(a["X_test"], b["X_test"])
    np.testing.assert_array_equal(a["X_test"], again["X_test"])
