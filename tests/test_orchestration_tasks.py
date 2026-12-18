"""Tests for orchestration.tasks (Phase 6): feature, segment and monitoring task logic.

Hand-made Silver rows (tests/factories.sale) and a hand-made SegmentModel, so no MLflow
or Delta is needed. as_of = 2011-12-10 (day after the last sale).
"""

from __future__ import annotations

from datetime import date

import pytest
from pyspark.sql import functions as F

from factories import SILVER_SCHEMA, sale
from features.customer_features import build_customer_features
from orchestration.tasks import (
    TaskCheckError,
    build_feature_snapshot,
    check_feature_snapshot,
    check_segments,
    refresh_customer_segments,
    segment_snapshot,
    snapshot_health,
)
from segmentation.naming import NamingError
from segmentation.outputs import SEGMENTS_COLUMNS
from segmentation.preprocessing import fit_preprocessor
from segmentation.profiling import SegmentModel

AS_OF = date(2011, 12, 10)
START = date(2009, 12, 1)
MODEL_FEATURES = ["monetary", "seasonal_revenue_share", "recency_days"]


@pytest.fixture(scope="module")
def silver(spark):
    rows = [
        # 1: big, frequent, recent, all year -> Loyal
        *[
            sale(f"A{m}", "X", qty=50, price="10.00", ts=f"2011-{m:02d}-05 10:00", cust=1)
            for m in range(1, 12)
        ],
        # 2: small, only in Q4 2011 -> Seasonal & New
        sale("B1", "X", qty=2, price="5.00", ts="2011-11-10 10:00", cust=2),
        sale("B2", "Y", qty=3, price="5.00", ts="2011-12-01 10:00", cust=2),
        # 3: one small order long ago -> Hibernating
        sale("C1", "X", qty=1, price="8.00", ts="2010-02-01 10:00", cust=3),
        # 4: medium, spring 2011
        sale("D1", "Y", qty=10, price="4.00", ts="2011-04-01 10:00", cust=4),
        sale("D2", "Y", qty=10, price="4.00", ts="2011-06-01 10:00", cust=4),
        # data start, unknown customer
        sale("Z0", "Z", qty=1, price="1.00", ts="2009-12-01 08:00", cust=None),
    ]
    sales = spark.createDataFrame(rows, SILVER_SCHEMA)
    returns = spark.createDataFrame(
        [sale("C9", "X", qty=-5, price="10.00", ts="2011-03-01 10:00", cust=1)], SILVER_SCHEMA
    )
    return sales, returns


@pytest.fixture(scope="module")
def features(silver):
    sales, returns = silver
    return build_customer_features(sales, returns, AS_OF, data_start=START)


def _model(features, centers=((2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 2.0))):
    params = fit_preprocessor(features, MODEL_FEATURES, [], clip_quantiles=(0.0, 1.0))
    return SegmentModel(
        algorithm="kmeans",
        k=3,
        seed=1,
        features=MODEL_FEATURES,
        centers=[list(c) for c in centers],
        preprocess=params.to_dict(),
    )


# ----------------------------------------------------------------------------- features


def _good_checks(**over):
    checks = {
        "customers": 4,
        "expected_customers": 4,
        "duplicate_keys": 0,
        "monetary_diff": 0.0,
        "single_day_customers": 1,
        "null_intervals": 1,
    }
    return {**checks, **over}


def test_check_feature_snapshot_passes_and_fails():
    assert check_feature_snapshot(_good_checks())["customers"] == 4
    with pytest.raises(TaskCheckError, match="expected 5"):
        check_feature_snapshot(_good_checks(expected_customers=5))
    with pytest.raises(TaskCheckError, match="duplicate"):
        check_feature_snapshot(_good_checks(duplicate_keys=1))
    with pytest.raises(TaskCheckError, match="monetary"):
        check_feature_snapshot(_good_checks(monetary_diff=3.5))
    with pytest.raises(TaskCheckError, match="NULL purchase intervals"):
        check_feature_snapshot(_good_checks(null_intervals=2))


def test_build_feature_snapshot_on_real_functions(silver):
    sales, returns = silver
    feats, checks = build_feature_snapshot(sales, returns, AS_OF, START)
    assert checks["customers"] == checks["expected_customers"] == 4
    assert feats.where("as_of_date = DATE'2011-12-10'").count() == 4


# ----------------------------------------------------------------------------- segments


def test_segment_snapshot_names_and_columns(features):
    out = segment_snapshot(features, _model(features), "run-123")
    assert out.columns == SEGMENTS_COLUMNS
    by_id = {r.customer_id: r for r in out.collect()}
    assert by_id[1].segment_name == "Loyal Customers"
    assert by_id[2].segment_name == "Seasonal & New"
    assert by_id[3].segment_name == "Hibernating"
    assert all(r.action_group and r.recommended_action for r in by_id.values())
    assert {r.model_run_id for r in by_id.values()} == {"run-123"}
    assert check_segments(out, 4)["rows"] == 4


def test_segment_snapshot_refuses_drifted_profiles(features):
    # one centre is highest on both monetary and seasonal share -> names no longer fit
    drifted = _model(features, centers=((2.0, 2.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 2.0)))
    with pytest.raises(NamingError):
        segment_snapshot(features, drifted, "run-123")


def test_check_segments_fails_on_count_and_missing(features):
    out = segment_snapshot(features, _model(features), "run-123")
    with pytest.raises(TaskCheckError, match="expected 5"):
        check_segments(out, 5)
    with pytest.raises(TaskCheckError, match="without a segment"):
        check_segments(
            out.withColumn(
                "action_group",
                F.when(F.col("customer_id") == 1, F.lit(None)).otherwise(F.col("action_group")),
            ),
            4,
        )


def test_refresh_segments_needs_a_feature_snapshot_and_a_run_id(spark, features):
    features.createOrReplaceTempView("t_features")
    with pytest.raises(TaskCheckError, match="no feature snapshot for 2011-01-01"):
        refresh_customer_segments(
            spark,
            features_table="t_features",
            segments_table="unused",
            as_of="2011-01-01",
            model_run_id="run-123",
            loader=lambda run_id: _model(features),
        )
    with pytest.raises(ValueError, match="run id is required"):
        refresh_customer_segments(
            spark,
            features_table="t_features",
            segments_table="unused",
            as_of=AS_OF,
            model_run_id="",
        )


# ----------------------------------------------------------------------------- monitoring stub


def _snap(spark, n, as_of=AS_OF):
    return spark.createDataFrame([(i, as_of) for i in range(n)], "customer_id INT, as_of_date DATE")


def test_snapshot_health(spark):
    ok = snapshot_health({"features": _snap(spark, 3), "scores": _snap(spark, 3)}, AS_OF)
    assert ok["rows"] == {"features": 3, "scores": 3}
    with pytest.raises(TaskCheckError, match="row counts differ"):
        snapshot_health({"features": _snap(spark, 3), "scores": _snap(spark, 2)}, AS_OF)
    with pytest.raises(TaskCheckError, match="scores has no rows"):
        snapshot_health(
            {"features": _snap(spark, 3), "scores": _snap(spark, 3, date(2011, 1, 1))}, AS_OF
        )
