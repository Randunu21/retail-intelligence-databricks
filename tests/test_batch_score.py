"""Tests for scoring.batch_score (Phase 6): dates, scoring contract, deciles, checks, run.

Hand-made Silver rows (tests/factories.sale) and a fake model (`predict_fn`), so no MLflow
or Databricks is needed. Data end in these tests: last sale 2011-12-09 -> as_of 2011-12-10.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from factories import SILVER_SCHEMA, sale
from modeling.build_training_set import MODEL_FEATURES
from scoring.batch_score import (
    SCORES_COLUMNS,
    ResolvedModel,
    ScoringError,
    add_score_deciles,
    build_scores_output,
    check_scores,
    data_start,
    decile_summary,
    resolve_as_of,
    resolve_model,
    run_batch_scoring,
    score_frame,
    scores_table_ddl,
    scoring_features,
    segments_for,
    snapshot_predicate,
)

AS_OF = date(2011, 12, 10)


@pytest.fixture
def sales_rows():
    return [
        sale("A1", "X", qty=2, price="5.00", ts="2010-06-01 10:00", cust=1),
        sale("A2", "Y", qty=1, price="3.00", ts="2011-11-20 10:00", cust=1),
        sale("B1", "X", qty=1, price="10.00", ts="2010-03-15 10:00", cust=2),
        sale("C1", "Z", qty=4, price="2.50", ts="2011-12-09 12:00", cust=3),  # last sale
        sale("D1", "Z", qty=1, price="1.00", ts="2009-12-01 08:00", cust=None),  # first sale
    ]


@pytest.fixture
def silver(spark, sales_rows):
    sales = spark.createDataFrame(sales_rows, SILVER_SCHEMA)
    returns = spark.createDataFrame(
        [sale("C9", "X", qty=-1, price="5.00", ts="2010-07-01 10:00", cust=1)], SILVER_SCHEMA
    )
    return sales, returns


def _segments(spark, ids, as_of=AS_OF, skip=()):
    rows = [(i, as_of, f"Seg {i % 3}", f"Group {i % 2}") for i in ids if i not in skip]
    return spark.createDataFrame(
        rows, "customer_id INT, as_of_date DATE, segment_name STRING, action_group STRING"
    )


def _scores(spark, n):
    """n customers with distinct scores; customer i has score (i) / (n + 1)."""
    pdf = pd.DataFrame(
        {"customer_id": np.arange(1, n + 1), "propensity_score": np.arange(1, n + 1) / (n + 1)}
    )
    return spark.createDataFrame(pdf).selectExpr(
        "CAST(customer_id AS INT) AS customer_id", "propensity_score"
    )


def _fake_predict(X: pd.DataFrame) -> np.ndarray:
    """Deterministic fake model: more recent customers score higher."""
    assert list(X.columns) == list(MODEL_FEATURES)  # the model-input contract
    assert all(t == "float64" for t in X.dtypes)
    return 1.0 / (1.0 + X["recency_days"].to_numpy())


class _FakeVersion:
    def __init__(self, version):
        self.version = version


class _FakeClient:
    def __init__(self, aliases):
        self.aliases = aliases

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            raise RuntimeError("RESOURCE_DOES_NOT_EXIST")
        return _FakeVersion(self.aliases[alias])


# ----------------------------------------------------------------------------- dates


def test_resolve_as_of_defaults_to_day_after_last_sale(silver):
    sales, _ = silver
    assert resolve_as_of(sales) == AS_OF
    assert resolve_as_of(sales, "") == AS_OF
    assert resolve_as_of(sales, "2011-06-01") == date(2011, 6, 1)


def test_resolve_as_of_refuses_dates_after_the_data(silver):
    sales, _ = silver
    with pytest.raises(ScoringError, match="after the data end"):
        resolve_as_of(sales, "2011-12-11")


def test_data_start_is_first_invoice_date_incl_unknown_customers(silver):
    sales, _ = silver
    assert data_start(sales) == date(2009, 12, 1)


# ----------------------------------------------------------------------------- scoring


def test_scoring_features_population_and_columns(silver):
    sales, returns = silver
    feats = scoring_features(sales, returns, AS_OF, date(2009, 12, 1))
    assert feats.columns == ["customer_id", *MODEL_FEATURES]
    assert sorted(r.customer_id for r in feats.collect()) == [1, 2, 3]  # no NULL customer


def test_scoring_features_ignore_activity_on_or_after_as_of(spark, silver, sales_rows):
    sales, returns = silver
    later = spark.createDataFrame(
        [*sales_rows, sale("Z1", "Q", qty=99, price="9.00", ts="2011-06-02 10:00", cust=2)],
        SILVER_SCHEMA,
    )
    cut = date(2011, 6, 1)
    a = scoring_features(sales, returns, cut, date(2009, 12, 1)).orderBy("customer_id")
    b = scoring_features(later, returns, cut, date(2009, 12, 1)).orderBy("customer_id")
    assert a.collect() == b.collect()


def test_score_frame_keeps_order_and_contract(silver):
    sales, returns = silver
    pdf = scoring_features(sales, returns, AS_OF, date(2009, 12, 1)).orderBy("customer_id")
    out = score_frame(pdf.toPandas(), _fake_predict)
    assert list(out.columns) == ["customer_id", "propensity_score"]
    assert out["customer_id"].tolist() == [1, 2, 3]
    # customer 3 bought the day before as_of -> highest score with the fake model
    assert out["propensity_score"].idxmax() == 2


def test_score_frame_rejects_bad_model_output():
    pdf = pd.DataFrame({"customer_id": [1, 2], **{f: [1.0, 2.0] for f in MODEL_FEATURES}})
    with pytest.raises(ScoringError, match="returned 1 scores"):
        score_frame(pdf, lambda X: np.array([0.5]))
    with pytest.raises(ScoringError, match=r"\[0, 1\]"):
        score_frame(pdf, lambda X: np.array([0.5, 1.5]))
    with pytest.raises(ScoringError, match=r"\[0, 1\]"):
        score_frame(pdf, lambda X: np.array([0.5, np.nan]))


def test_score_frame_needs_every_feature():
    pdf = pd.DataFrame({"customer_id": [1], "recency_days": [3.0]})
    with pytest.raises(KeyError, match="missing feature columns"):
        score_frame(pdf, _fake_predict)


# ----------------------------------------------------------------------------- deciles


def test_deciles_equal_size_top_score_is_decile_1(spark):
    out = add_score_deciles(_scores(spark, 20)).collect()
    by_id = {r.customer_id: r.score_decile for r in out}
    assert by_id[20] == 1 and by_id[19] == 1  # two highest scores
    assert by_id[1] == 10
    sizes = pd.Series(list(by_id.values())).value_counts()
    assert sorted(sizes.index) == list(range(1, 11)) and set(sizes) == {2}


def test_deciles_break_ties_by_customer_id(spark):
    pdf = pd.DataFrame({"customer_id": list(range(1, 11)), "propensity_score": [0.5] * 10})
    df = spark.createDataFrame(pdf).selectExpr(
        "CAST(customer_id AS INT) AS customer_id", "propensity_score"
    )
    out = {r.customer_id: r.score_decile for r in add_score_deciles(df).collect()}
    assert out == {i: i for i in range(1, 11)}


# ----------------------------------------------------------------------------- output + checks


def test_build_scores_output_columns_and_checks_pass(spark):
    out = build_scores_output(_scores(spark, 25), _segments(spark, range(1, 26)), AS_OF, "2")
    assert out.columns == SCORES_COLUMNS
    stats = check_scores(out, expected_customers=25)
    assert stats["rows"] == 25 and stats["n_deciles"] == 10
    assert (stats["decile_size_min"], stats["decile_size_max"]) == (2, 3)
    row = out.where("customer_id = 25").first()
    assert row.score_decile == 1 and row.model_version == 2 and row.as_of_date == AS_OF
    assert row.segment_name == "Seg 1" and row.scored_at is not None
    summary = decile_summary(out).collect()
    assert [r.score_decile for r in summary] == list(range(1, 11))
    assert summary[0].min_score > summary[-1].max_score


def test_check_scores_fails_on_missing_segment(spark):
    out = build_scores_output(
        _scores(spark, 12), _segments(spark, range(1, 13), skip={5}), AS_OF, 2
    )
    assert out.count() == 12  # left join keeps the customer ...
    with pytest.raises(ScoringError, match="1 customers without a segment"):
        check_scores(out, expected_customers=12)  # ... so the check catches it


def test_check_scores_fails_on_wrong_count_and_duplicates(spark):
    out = build_scores_output(_scores(spark, 12), _segments(spark, range(1, 13)), AS_OF, 2)
    with pytest.raises(ScoringError, match="expected 13"):
        check_scores(out, expected_customers=13)
    with pytest.raises(ScoringError, match="duplicate customer_id"):
        check_scores(out.unionByName(out.limit(1)), expected_customers=13)


def test_segments_for_requires_the_snapshot(spark):
    segs = _segments(spark, [1, 2], as_of=date(2011, 1, 1))
    with pytest.raises(ScoringError, match="run the segmentation refresh"):
        segments_for(segs, AS_OF)
    assert segments_for(segs, "2011-01-01").count() == 2


# ----------------------------------------------------------------------------- table + registry


def test_ddl_has_primary_key_clustering_and_comments():
    ddl = scores_table_ddl("retail.gold.customer_scores")
    assert "CONSTRAINT customer_scores_pk PRIMARY KEY (customer_id, as_of_date)" in ddl
    assert "CLUSTER BY (as_of_date)" in ddl
    assert "customer_id INT NOT NULL" in ddl and "score_decile INT COMMENT" in ddl
    assert snapshot_predicate(AS_OF) == "as_of_date = DATE'2011-12-10'"


def test_resolve_model_pins_the_version():
    m = resolve_model(_FakeClient({"champion": "2"}), "retail.ml.repeat_purchase_model")
    assert m == ResolvedModel("retail.ml.repeat_purchase_model", "champion", "2")
    assert m.uri == "models:/retail.ml.repeat_purchase_model/2"
    with pytest.raises(ScoringError, match="no @champion"):
        resolve_model(_FakeClient({}), "m")


def test_run_batch_scoring_end_to_end_dry_run(spark, silver):
    sales, returns = silver
    sales.createOrReplaceTempView("t_sales")
    returns.createOrReplaceTempView("t_returns")
    _segments(spark, [1, 2, 3]).createOrReplaceTempView("t_segments")
    loaded = []

    def loader(uri):
        loaded.append(uri)
        return _fake_predict

    summary = run_batch_scoring(
        spark,
        sales_table="t_sales",
        returns_table="t_returns",
        segments_table="t_segments",
        scores_table="unused",
        model_name="retail.ml.repeat_purchase_model",
        client=_FakeClient({"champion": "7"}),
        loader=loader,
        dry_run=True,
    )
    assert loaded == ["models:/retail.ml.repeat_purchase_model/7"]  # pinned, not the alias
    assert summary["as_of_date"] == "2011-12-10" and summary["model_version"] == 7
    assert summary["rows"] == 3 and summary["missing_segment"] == 0
    assert summary["written"] is False
    assert summary["n_deciles"] == 3  # fewer customers than deciles: one per customer
