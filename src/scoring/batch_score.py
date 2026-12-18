"""Batch scoring (Phase 6): champion model -> `retail.gold.customer_scores`.

One run scores every known customer on one date (`as_of`):

1. features with the SAME code as training (`modeling.build_training_set.snapshot_features`,
   activity strictly before `as_of`) -> no training/serving skew;
2. `@champion` is resolved to a version number ONCE and that exact version is loaded
   (`models:/<name>/<version>`), so `model_version` in the table is what really scored the
   rows, even if someone moves the alias while the job runs;
3. `modeling.dataset.prepare_features` (the model-input contract) -> pyfunc -> P(repeat);
4. `score_decile` (1 = top 10 % of scores), the customer's segment and action group from
   `retail.gold.customer_segments` for the same `as_of_date`;
5. checks (every customer exactly once, every customer has a segment, scores in [0, 1],
   10 deciles of equal size +-1) BEFORE writing;
6. write with `replaceWhere as_of_date = ...`: re-running a date replaces that date only,
   other dates stay (history for Phase 7 monitoring).

Why the model is applied in pandas on the driver: ~6k customers x 23 features is tiny, and
the pyfunc model is a pickled scikit-learn/LightGBM object. `mlflow.pyfunc.spark_udf` is the
route for millions of rows (it ships the model to executors and needs a matching Python
environment on them). The Spark parts (features, deciles, joins, write) stay in Spark.

Everything except `load_champion` / `run_batch_scoring` is pure (DataFrame in, DataFrame
out, or an injected `predict_fn`) and unit-tested locally.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from features.customer_features import default_as_of
from modeling.build_training_set import MODEL_FEATURES, snapshot_features
from modeling.dataset import prepare_features
from modeling.promote import CHAMPION, alias_version, positive_scores

N_DECILES = 10

SCORES_SCHEMA: list[tuple[str, str, str]] = [
    ("customer_id", "INT", "Customer id (primary key, with as_of_date)"),
    ("as_of_date", "DATE", "Scoring date: features use activity strictly before this date"),
    ("segment_name", "STRING", "Customer segment on as_of_date (retail.gold.customer_segments)"),
    ("action_group", "STRING", "Rule-based action group inside the segment"),
    (
        "propensity_score",
        "DOUBLE",
        "P(at least one order in [as_of_date, as_of_date + 90 days)) from the champion model",
    ),
    ("score_decile", "INT", "1 = top 10 % of scores on this date ... 10 = bottom 10 %"),
    ("model_version", "INT", "Version of retail.ml.repeat_purchase_model that scored the row"),
    ("scored_at", "TIMESTAMP", "When the row was written"),
]
SCORES_COLUMNS = [c for c, _, _ in SCORES_SCHEMA]
TABLE_COMMENT = (
    "Repeat-purchase propensity per customer and scoring date (champion model, 90-day "
    "horizon) with segment and decile. Written by jobs/batch_score (Phase 6)."
)


class ScoringError(RuntimeError):
    """A check failed; nothing is written."""


# ----------------------------------------------------------------------------- dates


def resolve_as_of(sales: DataFrame, as_of: date | str | None = None) -> date:
    """Scoring date. Empty -> the day after the last sale (the dataset's 'today').

    A date after that is refused: there is no data to know who the customers are then.
    """
    latest = default_as_of(sales)
    if as_of in (None, ""):
        return latest
    d = date.fromisoformat(str(as_of))
    if d > latest:
        raise ScoringError(f"as_of {d} is after the data end (latest possible {latest})")
    return d


def data_start(sales: DataFrame) -> date:
    """First invoice date in the data (needed by the feature builder, as in training)."""
    return sales.agg(F.min("invoice_date").alias("d")).first()["d"]


# ----------------------------------------------------------------------------- scoring


def scoring_features(
    sales: DataFrame,
    returns: DataFrame,
    as_of: date | str,
    start: date | str,
    features: Sequence[str] = MODEL_FEATURES,
) -> DataFrame:
    """customer_id + model features for every known customer with a purchase before as_of."""
    return snapshot_features(sales, returns, as_of, start).select("customer_id", *features)


def score_frame(
    pdf: pd.DataFrame,
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    features: Sequence[str] = MODEL_FEATURES,
) -> pd.DataFrame:
    """customer_id, propensity_score (float64) for the rows of `pdf`, same order."""
    X = prepare_features(pdf, features)
    p = np.asarray(predict_fn(X), dtype="float64").ravel()
    if p.shape[0] != len(pdf):
        raise ScoringError(f"model returned {p.shape[0]} scores for {len(pdf)} rows")
    if p.size and (not np.all(np.isfinite(p)) or p.min() < 0.0 or p.max() > 1.0):
        raise ScoringError("scores must be finite probabilities in [0, 1]")
    return pd.DataFrame(
        {"customer_id": pdf["customer_id"].astype("int64").to_numpy(), "propensity_score": p}
    )


def add_score_deciles(
    df: DataFrame,
    score_col: str = "propensity_score",
    id_col: str = "customer_id",
    n: int = N_DECILES,
) -> DataFrame:
    """score_decile: 1 = highest scores. Ties broken by id so the result is deterministic.

    `ntile` over one global ordering: fine for thousands of rows (one partition). For
    millions, bucket by approximate quantiles instead (`approxQuantile` + `Bucketizer`).
    """
    w = Window.orderBy(F.col(score_col).desc(), F.col(id_col).asc())
    return df.withColumn("score_decile", F.ntile(n).over(w))


def segments_for(segments: DataFrame, as_of: date | str) -> DataFrame:
    """customer_id, segment_name, action_group of the snapshot as_of (must exist)."""
    snap = segments.where(F.col("as_of_date") == F.to_date(F.lit(str(as_of)))).select(
        "customer_id", "segment_name", "action_group"
    )
    if snap.limit(1).count() == 0:
        raise ScoringError(
            f"no customer segments for as_of_date {as_of}: run the segmentation refresh first"
        )
    return snap


def build_scores_output(
    scores: DataFrame, segments: DataFrame, as_of: date | str, model_version: int | str
) -> DataFrame:
    """scores (customer_id, propensity_score) + segments -> table columns.

    LEFT join from scores, so a customer without a segment shows up as NULL and fails
    `check_scores` instead of silently disappearing (an inner join would hide it).
    """
    types = {c: t for c, t, _ in SCORES_SCHEMA}
    out = (
        add_score_deciles(scores)
        .join(segments, "customer_id", "left")
        .withColumn("as_of_date", F.to_date(F.lit(str(as_of))))
        .withColumn("model_version", F.lit(int(model_version)))
        .withColumn("scored_at", F.current_timestamp())
    )
    return out.select([F.col(c).cast(types[c]).alias(c) for c in SCORES_COLUMNS])


def check_scores(df: DataFrame, expected_customers: int, n: int = N_DECILES) -> dict:
    """One aggregation; raises ScoringError listing every failed check."""
    row = df.agg(
        F.count(F.lit(1)).alias("rows"),
        F.countDistinct("customer_id").alias("customers"),
        F.sum(F.col("segment_name").isNull().cast("int")).alias("missing_segment"),
        F.sum(F.col("propensity_score").isNull().cast("int")).alias("null_scores"),
        F.min("propensity_score").alias("min_score"),
        F.max("propensity_score").alias("max_score"),
        F.avg("propensity_score").alias("mean_score"),
        F.countDistinct("score_decile").alias("n_deciles"),
        F.countDistinct("model_version").alias("n_model_versions"),
    ).first()
    stats = row.asDict()
    sizes = [r["n"] for r in df.groupBy("score_decile").agg(F.count(F.lit(1)).alias("n")).collect()]
    stats["decile_size_min"], stats["decile_size_max"] = min(sizes), max(sizes)

    problems = []
    if stats["rows"] != expected_customers:
        problems.append(f"{stats['rows']} rows, expected {expected_customers}")
    if stats["customers"] != stats["rows"]:
        problems.append("duplicate customer_id")
    if stats["missing_segment"]:
        problems.append(f"{stats['missing_segment']} customers without a segment")
    if stats["null_scores"]:
        problems.append(f"{stats['null_scores']} NULL scores")
    if stats["min_score"] is not None and not (
        0.0 <= stats["min_score"] <= stats["max_score"] <= 1.0
    ):
        problems.append("scores outside [0, 1]")
    if stats["n_deciles"] != min(n, expected_customers):
        problems.append(f"{stats['n_deciles']} deciles, expected {n}")
    if stats["decile_size_max"] - stats["decile_size_min"] > 1:
        problems.append("unequal decile sizes")
    if stats["n_model_versions"] != 1:
        problems.append("more than one model version")
    if problems:
        raise ScoringError("; ".join(problems))
    return stats


def decile_summary(df: DataFrame) -> DataFrame:
    """Per decile: customers, min / mean / max score (for the notebook and the job log)."""
    return (
        df.groupBy("score_decile")
        .agg(
            F.count(F.lit(1)).alias("customers"),
            F.min("propensity_score").alias("min_score"),
            F.avg("propensity_score").alias("mean_score"),
            F.max("propensity_score").alias("max_score"),
        )
        .orderBy("score_decile")
    )


# ----------------------------------------------------------------------------- table


def _sql_string(text: str) -> str:
    return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"


def scores_table_ddl(table_name: str) -> str:
    lines = []
    for name, dtype, comment in SCORES_SCHEMA:
        nn = " NOT NULL" if name in ("customer_id", "as_of_date") else ""
        lines.append(f"  {name} {dtype}{nn} COMMENT {_sql_string(comment)}")
    short = table_name.split(".")[-1]
    lines.append(f"  CONSTRAINT {short}_pk PRIMARY KEY (customer_id, as_of_date)")
    body = ",\n".join(lines)
    return (
        f"CREATE TABLE IF NOT EXISTS {table_name} (\n{body}\n)\nUSING DELTA\n"
        f"CLUSTER BY (as_of_date)\nCOMMENT {_sql_string(TABLE_COMMENT)}"
    )


def snapshot_predicate(as_of: date | str) -> str:
    return f"as_of_date = DATE'{as_of}'"


def write_scores(df: DataFrame, table_name: str, as_of: date | str) -> None:
    """Replace the rows of this as_of_date only (idempotent; other dates kept)."""
    (
        df.select(*SCORES_COLUMNS)
        .write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", snapshot_predicate(as_of))
        .saveAsTable(table_name)
    )


# ----------------------------------------------------------------------------- registry


@dataclass(frozen=True)
class ResolvedModel:
    name: str
    alias: str
    version: str

    @property
    def uri(self) -> str:
        """Pinned version URI (not the alias), so the scored version can't change mid-run."""
        return f"models:/{self.name}/{self.version}"


def resolve_model(client, name: str, alias: str = CHAMPION) -> ResolvedModel:
    version = alias_version(client, name, alias)
    if version is None:
        raise ScoringError(f"{name} has no @{alias} alias")
    return ResolvedModel(name, alias, version)


def load_predict_fn(uri: str) -> Callable[[pd.DataFrame], np.ndarray]:
    """Generic pyfunc loader -> function returning P(repeat) (see modeling.promote)."""
    import mlflow

    model = mlflow.pyfunc.load_model(uri)
    return lambda X: positive_scores(model.predict(X))


# ----------------------------------------------------------------------------- end to end


def run_batch_scoring(
    spark: SparkSession,
    *,
    sales_table: str,
    returns_table: str,
    segments_table: str,
    scores_table: str,
    model_name: str,
    alias: str = CHAMPION,
    as_of: date | str | None = None,
    client=None,
    loader: Callable[[str], Callable] = load_predict_fn,
    dry_run: bool = False,
) -> dict:
    """Score one date and write it (unless dry_run). Returns a summary dict."""
    sales, returns = spark.table(sales_table), spark.table(returns_table)
    scoring_date = resolve_as_of(sales, as_of)

    if client is None:
        from mlflow import MlflowClient

        client = MlflowClient(registry_uri="databricks-uc")
    model = resolve_model(client, model_name, alias)
    predict_fn = loader(model.uri)

    feats = scoring_features(sales, returns, scoring_date, data_start(sales))
    pdf = feats.orderBy("customer_id").toPandas()
    scored = spark.createDataFrame(score_frame(pdf, predict_fn)).withColumn(
        "customer_id", F.col("customer_id").cast("int")
    )
    segs = segments_for(spark.table(segments_table), scoring_date)
    out = build_scores_output(scored, segs, scoring_date, model.version)
    checks = check_scores(out, expected_customers=len(pdf))

    if not dry_run:
        spark.sql(scores_table_ddl(scores_table))
        write_scores(out, scores_table, scoring_date)
    return {
        "as_of_date": str(scoring_date),
        "model_uri": model.uri,
        "model_alias": model.alias,
        "model_version": int(model.version),
        "written": not dry_run,
        **checks,
    }
