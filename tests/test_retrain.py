"""Tests for orchestration.retrain (Phase 6): incremental training-set plan, fingerprint,
skip logic, and the Phase 5 training recipe on a tiny synthetic problem."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from modeling.build_training_set import MODEL_FEATURES, SplitPlan, plan_cutoffs
from modeling.dataset import Split
from orchestration.retrain import (
    FINGERPRINT_TAG,
    RetrainConfig,
    assert_training_set_ok,
    plan_changes,
    train_challenger,
    training_fingerprint,
    version_with_fingerprint,
)
from orchestration.tasks import TaskCheckError

START = date(2009, 12, 1)


# ----------------------------------------------------------------------------- plan changes


def test_static_data_needs_no_rebuild():
    plan = plan_cutoffs(START, date(2011, 12, 10))
    build, delete = plan_changes(plan, dict(plan.cutoffs()))
    assert build == [] and delete == []


def test_new_data_moves_cutoffs_forward():
    old = plan_cutoffs(START, date(2011, 12, 10))
    new = plan_cutoffs(START, date(2012, 3, 10))  # three more months of data
    build, delete = plan_changes(new, dict(old.cutoffs()))
    built = dict(build)
    assert built[new.test_cutoff] == "test" and built[new.validation_cutoff] == "validation"
    # the old test cutoff is now inside the training range or gone; never kept as "test"
    assert (old.test_cutoff, "test") not in new.cutoffs()
    assert set(delete) == {c for c, _ in old.cutoffs()} - {c for c, _ in new.cutoffs()}
    # unchanged training cutoffs are not rebuilt
    assert old.train_cutoffs[0] not in built


def test_relabelled_cutoff_is_rebuilt():
    plan = SplitPlan((date(2010, 3, 1),), date(2010, 9, 1), date(2010, 12, 1))
    existing = {date(2010, 3, 1): "train", date(2010, 9, 1): "test", date(2010, 12, 1): "test"}
    build, delete = plan_changes(plan, existing)
    assert build == [(date(2010, 9, 1), "validation")] and delete == []


def test_training_set_checks():
    ok = {
        "duplicate_keys": 0,
        "null_labels": 0,
        "bad_labels": 0,
        "purchases_on_or_after_cutoff": 0,
        "min_recency_days": 1,
    }
    assert assert_training_set_ok(ok) == ok
    with pytest.raises(TaskCheckError, match="purchases_on_or_after_cutoff = 2"):
        assert_training_set_ok({**ok, "purchases_on_or_after_cutoff": 2})


# ----------------------------------------------------------------------------- fingerprint


def _training_rows(spark, flip=False, reverse=False):
    rows = []
    for i in range(6):
        cutoff = date(2011, 1, 1) if i < 3 else date(2011, 6, 1)
        label = int(i % 2 == 0)
        if flip and i == 4:
            label = 1 - label
        rows.append(
            (
                i,
                cutoff,
                "train" if i < 3 else "validation",
                label,
                *[float(i + j) for j in range(len(MODEL_FEATURES))],
            )
        )
    if reverse:
        rows = rows[::-1]
    cols = "customer_id INT, cutoff_date DATE, split STRING, label INT, " + ", ".join(
        f"{f} DOUBLE" for f in MODEL_FEATURES
    )
    return spark.createDataFrame(rows, cols)


def test_fingerprint_ignores_row_order_but_sees_label_changes(spark):
    a = training_fingerprint(_training_rows(spark))
    assert a == training_fingerprint(_training_rows(spark, reverse=True))
    assert a != training_fingerprint(_training_rows(spark, flip=True))
    assert len(a) == 16


class _V:
    def __init__(self, version, tags):
        self.version, self.tags = version, tags


class _Client:
    def __init__(self, versions):
        self.versions = {v.version: v for v in versions}

    def search_model_versions(self, _filter):
        return list(self.versions.values())

    def get_model_version(self, _name, version):
        return self.versions[version]


def test_version_with_fingerprint():
    client = _Client(
        [_V("1", {}), _V("2", {FINGERPRINT_TAG: "abc"}), _V("3", {FINGERPRINT_TAG: "abc"})]
    )
    assert version_with_fingerprint(client, "m", "abc") == "3"
    assert version_with_fingerprint(client, "m", "zzz") is None


# ----------------------------------------------------------------------------- training recipe


def _split(name, n, seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(MODEL_FEATURES))), columns=list(MODEL_FEATURES))
    y = (X["recency_days"] + 0.5 * rng.normal(size=n) < 0).astype(int).to_numpy()
    keys = pd.DataFrame({"customer_id": range(n), "cutoff_date": [date(2011, 1, 1)] * n})
    return Split(name, X, y, keys)


def test_train_challenger_is_reproducible_and_learns():
    # >= 500 rows per leaf is allowed by the Phase 5 search space -> needs a few thousand rows
    train, val = _split("train", 3000, 1), _split("validation", 1000, 2)
    config = RetrainConfig(n_trials=2)
    a = train_challenger(train, val, config)
    b = train_challenger(train, val, config)
    assert a.refit_gap < 1e-6
    assert a.best_params == b.best_params and a.best_iteration == b.best_iteration
    assert a.validation_metrics["roc_auc"] > 0.8
    assert len(a.trials) == 2
