"""Logic of the Phase 6 job tasks (the notebooks in `jobs/` only read parameters and call these).

DAG (one Databricks job, defined in the Asset Bundle):

    medallion_pipeline ─┬─> dq_log
                        └─> customer_features ─> customer_segments ─> batch_score ─> monitoring

Each task is **idempotent** (re-running a date replaces that date only) and **checks its own
output before writing** (or right after, for `CREATE OR REPLACE` tables), so a failed check
stops the run before bad data flows downstream.

`as_of` is resolved ONCE, by `customer_features` (empty = the day after the last sale), and
handed to the later tasks as a task value (`{{tasks.customer_features.values.as_of_date}}`),
so every table in one run is guaranteed to describe the same date.

Pure functions (DataFrames in, DataFrame / dict out) are unit-tested; `refresh_*` functions
add the reads and writes around them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from features.customer_features import build_customer_features, reconcile_features
from features.feature_store import snapshot_predicate, write_snapshot
from scoring.batch_score import data_start, resolve_as_of
from segmentation.naming import add_action_groups, name_segments, top_value_threshold
from segmentation.outputs import build_segments_output, segments_table_ddl, write_segments
from segmentation.profiling import SEGMENT_COL, SegmentModel
from transformations.dq_log import build_dq_log, rules_frame

SEGMENT_MODEL_ARTIFACT = "model/segment_model.json"  # logged by notebook 03 (final model run)
MONETARY_TOLERANCE = 0.01  # GBP: feature total vs Silver total (floating point only)


class TaskCheckError(RuntimeError):
    """A task's output failed a check; the task (and everything after it) stops."""


def _raise_if(problems: list[str], task: str) -> None:
    if problems:
        raise TaskCheckError(f"{task}: " + "; ".join(problems))


# ----------------------------------------------------------------------------- dq_log


def refresh_dq_log(spark: SparkSession, *, event_log_table: str, dq_table: str) -> dict:
    """Rebuild retail.silver.dq_log from the pipeline event log (same as notebook 01 §3)."""
    dq = build_dq_log(spark.table(event_log_table), rules_frame(spark))
    dq.writeTo(dq_table).using("delta").createOrReplace()
    row = (
        spark.table(dq_table)
        .agg(F.count(F.lit(1)).alias("rows"), F.max("run_ts").alias("latest_run_ts"))
        .first()
    )
    _raise_if(["dq_log is empty"] if not row["rows"] else [], "dq_log")
    return {"rows": row["rows"], "latest_run_ts": str(row["latest_run_ts"])}


# ----------------------------------------------------------------------------- features


def check_feature_snapshot(checks: Mapping) -> dict:
    """Assert the reconciliation numbers of `features.customer_features.reconcile_features`."""
    problems = []
    if checks["customers"] != checks["expected_customers"]:
        problems.append(f"{checks['customers']} customers, expected {checks['expected_customers']}")
    if checks["duplicate_keys"]:
        problems.append(f"{checks['duplicate_keys']} duplicate customer ids")
    if abs(checks["monetary_diff"]) > MONETARY_TOLERANCE:
        problems.append(f"monetary differs from Silver by {checks['monetary_diff']}")
    if checks["single_day_customers"] != checks["null_intervals"]:
        problems.append("single-day customers != NULL purchase intervals")
    _raise_if(problems, "customer_features")
    return dict(checks)


def build_feature_snapshot(
    sales: DataFrame, returns: DataFrame, as_of: date | str, start: date | str
) -> tuple[DataFrame, dict]:
    """Customer features as of `as_of` + checked reconciliation numbers (nothing written)."""
    features = build_customer_features(sales, returns, as_of, data_start=start)
    return features, check_feature_snapshot(reconcile_features(features, sales, returns, as_of))


def refresh_customer_features(
    spark: SparkSession,
    *,
    sales_table: str,
    returns_table: str,
    features_table: str,
    as_of: date | str | None = None,
) -> dict:
    """Resolve as_of, build + check the snapshot, replace it in the feature table."""
    sales, returns = spark.table(sales_table), spark.table(returns_table)
    as_of_date = resolve_as_of(sales, as_of)
    features, checks = build_feature_snapshot(sales, returns, as_of_date, data_start(sales))
    write_snapshot(features, features_table, as_of_date)
    return {"as_of_date": str(as_of_date), **checks}


# ----------------------------------------------------------------------------- segments


def load_segment_model(run_id: str, artifact: str = SEGMENT_MODEL_ARTIFACT) -> SegmentModel:
    """The recorded Phase 3 model (preprocessing params + centres) from its MLflow run."""
    import mlflow

    return SegmentModel.from_dict(mlflow.artifacts.load_dict(f"runs:/{run_id}/{artifact}"))


def segment_snapshot(features: DataFrame, model: SegmentModel, model_run_id: str) -> DataFrame:
    """Feature rows of ONE snapshot -> retail.gold.customer_segments rows (nothing written).

    Same steps as notebook 03 §6-7, without refitting: score with the recorded centres, check
    the names still match the centre profiles (`name_segments` raises if they don't), add the
    rule-based action groups (top-value threshold recomputed on this snapshot).
    """
    names = name_segments(model.centers, model.features)  # NamingError if profiles drifted
    assigned = model.score(features, keep=["customer_id"])
    segmented = features.join(assigned.select("customer_id", SEGMENT_COL), "customer_id")
    grouped = add_action_groups(segmented, names, top_value_threshold(features))
    return build_segments_output(grouped, model_run_id)


def check_segments(out: DataFrame, expected_customers: int) -> dict:
    row = out.agg(
        F.count(F.lit(1)).alias("rows"),
        F.countDistinct("customer_id").alias("customers"),
        F.sum(F.col("segment_name").isNull().cast("int")).alias("missing_segment"),
        F.sum(F.col("action_group").isNull().cast("int")).alias("missing_action_group"),
    ).first()
    problems = []
    if row["rows"] != expected_customers:
        problems.append(f"{row['rows']} rows, expected {expected_customers}")
    if row["customers"] != row["rows"]:
        problems.append("duplicate customer_id")
    if row["missing_segment"] or row["missing_action_group"]:
        problems.append("customers without a segment or action group")
    _raise_if(problems, "customer_segments")
    sizes = {
        r["segment_name"]: r["n"]
        for r in out.groupBy("segment_name").agg(F.count(F.lit(1)).alias("n")).collect()
    }
    return {"rows": row["rows"], "segment_sizes": sizes}


def refresh_customer_segments(
    spark: SparkSession,
    *,
    features_table: str,
    segments_table: str,
    as_of: date | str,
    model_run_id: str,
    loader: Callable[[str], SegmentModel] = load_segment_model,
) -> dict:
    """Score the as_of feature snapshot with the recorded model, check, replace the snapshot."""
    if not model_run_id:
        raise ValueError("segment model run id is required")
    features = spark.table(features_table).where(snapshot_predicate(as_of))
    n = features.count()
    _raise_if([f"no feature snapshot for {as_of}"] if n == 0 else [], "customer_segments")
    out = segment_snapshot(features, loader(model_run_id), model_run_id)
    checks = check_segments(out, n)
    spark.sql(segments_table_ddl(segments_table))
    write_segments(out, segments_table, as_of)
    return {"as_of_date": str(as_of), "model_run_id": model_run_id, **checks}


# ----------------------------------------------------------------------------- monitoring stub


def snapshot_health(tables: Mapping[str, DataFrame], as_of: date | str) -> dict:
    """Rows per table for one as_of_date; every table must have the same, non-zero count.

    Placeholder for the monitoring task until Phase 7 adds drift and performance checks:
    it proves that the features, segments and scores of this run describe the same customers.
    """
    counts = {name: df.where(snapshot_predicate(as_of)).count() for name, df in tables.items()}
    problems = [f"{name} has no rows for {as_of}" for name, n in counts.items() if n == 0]
    if len(set(counts.values())) > 1:
        problems.append(f"row counts differ: {counts}")
    _raise_if(problems, "monitoring")
    return {"as_of_date": str(as_of), "rows": counts}
