# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 06 · Orchestration, batch scoring and CI/CD
# MAGIC
# MAGIC Goal: run the whole platform as **one scheduled Databricks job defined in code**
# MAGIC (Asset Bundle), deployed by **GitHub Actions** on every merge to `main`, ending in a
# MAGIC batch-scored Gold table `retail.gold.customer_scores`.
# MAGIC
# MAGIC | Section | What it does | Step |
# MAGIC |---|---|---|
# MAGIC | 1 | **Free Edition probe**: identity, service principals API, serving endpoints, the existing pipeline's settings (needed to put it in the bundle) | 6.1 |
# MAGIC | 2 | **Batch scoring**: champion model → `retail.gold.customer_scores`, checks, idempotent re-run | 6.2 |
# MAGIC | 3 | **Job tasks by hand**: dq_log → features → segments → scoring → health, in DAG order, proving the refresh reproduces Phases 1–5 | 6.3 |
# MAGIC | 4 | **Optional retrain + promote**: incremental training set, skip-if-unchanged, promotion rule on the newest labelled cutoff | 6.4 |
# MAGIC
# MAGIC The job itself runs thin notebooks in `jobs/`; all logic is in `src/` (unit-tested). This
# MAGIC notebook runs the same functions step by step and explains the decisions.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Install LightGBM and Optuna
# MAGIC
# MAGIC The champion (v2) is a LightGBM model. Loading its pickle needs `lightgbm` importable;
# MAGIC serverless doesn't ship it. Optuna is for the retrain in section 4. Same version lines
# MAGIC as training (recorded in Phase 5).

# COMMAND ----------

# MAGIC %pip install --quiet "lightgbm>=4.7,<4.8" "optuna>=5.1,<5.2"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Make `src/` importable

# COMMAND ----------

import sys
from pathlib import Path

REPO_DIR = Path.cwd().parent
SRC_DIR = str(REPO_DIR / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
print("src on path:", SRC_DIR)

# COMMAND ----------

# MAGIC %load_ext autoreload
# MAGIC %autoreload 2

# COMMAND ----------

import json

import mlflow
from pyspark.sql import functions as F

from common.tables import (
    CHAMPION_ALIAS,
    GOLD_CUSTOMER_SCORES,
    GOLD_CUSTOMER_SEGMENTS,
    ML_CUSTOMER_FEATURES,
    ML_PROPENSITY_MODEL,
    PIPELINE_EVENT_LOG,
    SILVER_DQ_LOG,
    SILVER_RETURNS,
    SILVER_SALES,
)

# Final customer segmentation model (Phase 3, recorded in PROGRESS_LOG.md). The job gets it
# as a bundle variable; here it's a constant.
SEGMENT_MODEL_RUN_ID = "cde7c22478fc4656a76f6d458e7137e3"

mlflow.set_registry_uri("databricks-uc")
USER = spark.sql("SELECT current_user() AS u").first()["u"]
print("user:", USER)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Free Edition probe (6.1)
# MAGIC
# MAGIC What the docs say (checked 2026-11-27):
# MAGIC - **Jobs**: available, max **5 concurrent job tasks** per account.
# MAGIC - **Asset Bundles** (renamed *Declarative Automation Bundles*): not listed as unsupported.
# MAGIC   They are a CLI feature that calls the normal workspace APIs (jobs, pipelines, workspace
# MAGIC   files), so they should work; proven when `bundle deploy` succeeds (step 6.5).
# MAGIC - **Service principals**: Free Edition has **no account console / account-level APIs**,
# MAGIC   but workspace admins can add service principals and create OAuth secrets for them in
# MAGIC   workspace settings. GitHub OIDC federation needs an account-level federation policy →
# MAGIC   not available. Plan: OAuth M2M with a client secret; PAT as the fallback.
# MAGIC - **Model Serving**: limited number of active endpoints, no GPU, no provisioned throughput.
# MAGIC
# MAGIC The probe below checks what the workspace APIs actually allow from here, and prints the
# MAGIC existing pipeline's settings: the bundle (6.5) must reproduce them exactly.

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()  # notebook auth, no token needed
probe = {}


def check(name, fn):
    try:
        probe[name] = {"ok": True, "result": fn()}
    except Exception as e:  # record the failure instead of stopping the probe
        probe[name] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}


me = w.current_user.me()
check("is_workspace_admin", lambda: any(g.display == "admins" for g in (me.groups or [])))
check(
    "service_principals_api",
    lambda: [sp.display_name for sp in w.service_principals.list()],
)
check(
    "serving_endpoints_api",
    lambda: [(e.name, str(e.state.ready) if e.state else None) for e in w.serving_endpoints.list()],
)
check("jobs_in_workspace", lambda: sum(1 for _ in w.jobs.list()))
check(
    "pipelines",
    lambda: [(p.name, p.pipeline_id, str(p.state)) for p in w.pipelines.list_pipelines()],
)
print(json.dumps(probe, indent=2, default=str))

# COMMAND ----------

# MAGIC %md
# MAGIC ### The existing pipeline's settings
# MAGIC
# MAGIC `retail_medallion` was created in the UI (Phase 1). The bundle will **take it over**
# MAGIC (`databricks bundle deployment bind`) instead of creating a second pipeline: a second
# MAGIC pipeline can't write tables the first one owns, and Free Edition allows one active
# MAGIC pipeline per type. Paste this output into the chat for step 6.5.

# COMMAND ----------

pipeline = next(p for p in w.pipelines.list_pipelines() if p.name == "retail_medallion")
spec = w.pipelines.get(pipeline.pipeline_id).spec.as_dict()
print("pipeline_id:", pipeline.pipeline_id)
print(json.dumps(spec, indent=2, default=str))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Batch scoring (6.2)
# MAGIC
# MAGIC One scoring run = every known customer on one date (`as_of`), scored by `@champion`.
# MAGIC
# MAGIC | Step | Function | Why |
# MAGIC |---|---|---|
# MAGIC | date | `resolve_as_of` | empty = day after the last sale (2011-12-10 here); a later date is refused |
# MAGIC | features | `scoring_features` → `snapshot_features` | **the training code**, strictly before `as_of`: no training/serving skew |
# MAGIC | model | `resolve_model` | alias → version **once**, then load `models:/…/<version>`: the version written to the table is the one that really scored |
# MAGIC | score | `score_frame` → `prepare_features` | the model-input contract (23 features, order, float64) |
# MAGIC | deciles | `add_score_deciles` | 1 = top 10 %; ties broken by `customer_id` (deterministic) |
# MAGIC | segment | `segments_for` + LEFT join | a customer without a segment fails the check instead of vanishing |
# MAGIC | checks | `check_scores` | count = population, unique ids, all segmented, scores in [0, 1], 10 equal deciles, 1 model version |
# MAGIC | write | `write_scores` | `replaceWhere as_of_date = …` |
# MAGIC
# MAGIC **Append vs overwrite (interview point).**
# MAGIC - *Plain append*: keeps history, but every re-run of the same date (a retry, or the weekly
# MAGIC   schedule on this static dataset) adds a duplicate copy → not idempotent.
# MAGIC - *Full overwrite*: idempotent, but destroys earlier dates, which Phase 7 needs (score
# MAGIC   drift between runs; real performance once each date's 90-day labels mature).
# MAGIC - **Chosen: overwrite one snapshot (`replaceWhere`)**: idempotent per date AND keeps
# MAGIC   history; same pattern as the feature and segment tables. (A `MERGE` on
# MAGIC   `(customer_id, as_of_date)` would also work, but can't delete rows of customers that
# MAGIC   are no longer in a re-scored snapshot.)
# MAGIC
# MAGIC **Batch vs real-time (interview point).** The decision this score drives (who gets a
# MAGIC retention campaign this week) is made in batches, the features change only when new orders
# MAGIC arrive (daily at most), and there's no user-facing request to answer in milliseconds. So a
# MAGIC scheduled batch table is cheaper, simpler and auditable (every score is stored with the
# MAGIC model version). Real-time serving would need an endpoint that is always on plus online
# MAGIC features (online tables aren't on Free Edition); it pays off only for in-session use cases
# MAGIC such as on-site recommendations.
# MAGIC
# MAGIC **Pandas on the driver vs `spark_udf`.** ~6k rows × 23 features: the driver scores it in
# MAGIC well under a second. `mlflow.pyfunc.spark_udf` distributes the model to executors; that's
# MAGIC the route at millions of rows.

# COMMAND ----------

from scoring.batch_score import (
    data_start,
    decile_summary,
    resolve_as_of,
    resolve_model,
    run_batch_scoring,
)

sales, returns = spark.table(SILVER_SALES), spark.table(SILVER_RETURNS)
AS_OF = resolve_as_of(sales)
champion = resolve_model(mlflow.MlflowClient(registry_uri="databricks-uc"), ML_PROPENSITY_MODEL)
print("as_of:", AS_OF, "| data start:", data_start(sales))
print("champion:", champion)

# COMMAND ----------

summary = run_batch_scoring(
    spark,
    sales_table=SILVER_SALES,
    returns_table=SILVER_RETURNS,
    segments_table=GOLD_CUSTOMER_SEGMENTS,
    scores_table=GOLD_CUSTOMER_SCORES,
    model_name=ML_PROPENSITY_MODEL,
    alias=CHAMPION_ALIAS,
    as_of=AS_OF,
)
print(json.dumps(summary, indent=2, default=str))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Read back: deciles and segments
# MAGIC
# MAGIC Read straight from the table (no `.cache()`: this notebook rewrites it, see Phase 4).

# COMMAND ----------

scores = spark.table(GOLD_CUSTOMER_SCORES).where(F.col("as_of_date") == F.lit(AS_OF))
assert scores.agg(F.countDistinct("model_version")).first()[0] == 1
assert scores.first()["model_version"] == int(champion.version)
display(decile_summary(scores))

# COMMAND ----------

display(
    scores.groupBy("segment_name")
    .agg(
        F.count(F.lit(1)).alias("customers"),
        F.round(F.avg("propensity_score"), 4).alias("mean_score"),
        F.round(F.avg((F.col("score_decile") <= 2).cast("double")), 4).alias("share_top_20pct"),
    )
    .orderBy(F.desc("mean_score"))
)

# COMMAND ----------

display(
    scores.groupBy("action_group")
    .agg(
        F.count(F.lit(1)).alias("customers"),
        F.round(F.avg("propensity_score"), 4).alias("mean_score"),
        F.round(F.expr("percentile_approx(propensity_score, 0.5)"), 4).alias("median_score"),
    )
    .orderBy(F.desc("mean_score"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Idempotency: score the same date again
# MAGIC
# MAGIC A second run must leave the same rows (same count, same scores), only `scored_at` moves.

# COMMAND ----------

before = scores.select("customer_id", "propensity_score", "score_decile").orderBy("customer_id")
before_rows = before.collect()

run_batch_scoring(
    spark,
    sales_table=SILVER_SALES,
    returns_table=SILVER_RETURNS,
    segments_table=GOLD_CUSTOMER_SEGMENTS,
    scores_table=GOLD_CUSTOMER_SCORES,
    model_name=ML_PROPENSITY_MODEL,
    as_of=AS_OF,
)
after = (
    spark.table(GOLD_CUSTOMER_SCORES)
    .where(F.col("as_of_date") == F.lit(AS_OF))
    .select("customer_id", "propensity_score", "score_decile")
    .orderBy("customer_id")
)
after_rows = after.collect()
total_rows = spark.table(GOLD_CUSTOMER_SCORES).count()
print("rows before / after:", len(before_rows), len(after_rows), "| table total:", total_rows)
assert before_rows == after_rows, "re-run changed the scores"
print("idempotent: OK")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results to paste into the chat
# MAGIC
# MAGIC The summary from the first run (above), the decile and segment tables, and the
# MAGIC idempotency line. They go into `PROGRESS_LOG.md` (no numbers are typed by hand).

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. The job's tasks, by hand (6.3)
# MAGIC
# MAGIC The job (6.5) runs one thin notebook per task from `jobs/`; each only reads its parameters
# MAGIC and calls a function in `src/orchestration/tasks.py`. Here the same functions run in DAG
# MAGIC order, so a failure shows up now instead of in the first scheduled run.
# MAGIC
# MAGIC ```
# MAGIC medallion_pipeline ─┬─> dq_log
# MAGIC                     └─> customer_features ─> customer_segments ─> batch_score ─> monitoring
# MAGIC ```
# MAGIC
# MAGIC | Task | Function | Writes | Checked before / after writing |
# MAGIC |---|---|---|---|
# MAGIC | dq_log | `refresh_dq_log` | `silver.dq_log` (CREATE OR REPLACE) | not empty |
# MAGIC | customer_features | `refresh_customer_features` | `ml.customer_features` (snapshot) | `reconcile_features`: count, duplicates, monetary vs Silver, intervals |
# MAGIC | customer_segments | `refresh_customer_segments` | `gold.customer_segments` (snapshot) | names still fit the centres, every customer segmented once |
# MAGIC | batch_score | `run_batch_scoring` | `gold.customer_scores` (snapshot) | section 2 |
# MAGIC | monitoring | `snapshot_health` | nothing yet (Phase 7) | same row count in all three tables |
# MAGIC
# MAGIC **One date per run (interview point).** Only `customer_features` resolves `as_of`; it
# MAGIC publishes it as a **task value** and the later tasks receive
# MAGIC `{{tasks.customer_features.values.as_of_date}}`. If every task worked out "today" by itself,
# MAGIC a run crossing midnight (or new data landing mid-run) could mix dates across tables.
# MAGIC
# MAGIC **Segments are re-scored, not re-clustered (interview point).** Refitting KMeans every run
# MAGIC would renumber and reshape the segments (and isn't bit-reproducible here, Phase 3), so
# MAGIC campaigns couldn't track a customer's segment over time. The job applies the recorded
# MAGIC model; re-clustering is a deliberate, reviewed decision, triggered by monitoring (Phase 7)
# MAGIC when `name_segments` fails or segment migration gets large.
# MAGIC
# MAGIC **The proof below:** on this static dataset, the refresh must reproduce the Phase 3
# MAGIC features and segments exactly (only `computed_at` / `scored_at` change).

# COMMAND ----------

from orchestration.tasks import (
    refresh_customer_features,
    refresh_customer_segments,
    refresh_dq_log,
    snapshot_health,
)


def snapshot_rows(table, as_of, drop):
    """Rows of one snapshot without the write-time column (read now, not cached)."""
    return spark.table(table).where(F.col("as_of_date") == F.lit(as_of)).drop(*drop).collect()


features_before = snapshot_rows(ML_CUSTOMER_FEATURES, AS_OF, ["computed_at"])
segments_before = snapshot_rows(GOLD_CUSTOMER_SEGMENTS, AS_OF, ["scored_at"])
print("before:", len(features_before), "feature rows,", len(segments_before), "segment rows")

# COMMAND ----------

dq_summary = refresh_dq_log(spark, event_log_table=PIPELINE_EVENT_LOG, dq_table=SILVER_DQ_LOG)
print("dq_log:", dq_summary)

feat_summary = refresh_customer_features(
    spark,
    sales_table=SILVER_SALES,
    returns_table=SILVER_RETURNS,
    features_table=ML_CUSTOMER_FEATURES,
    as_of=None,  # the job leaves it empty too -> day after the last sale
)
RUN_AS_OF = feat_summary["as_of_date"]  # what the job passes on as a task value
print("features:", json.dumps(feat_summary, default=str))

seg_summary = refresh_customer_segments(
    spark,
    features_table=ML_CUSTOMER_FEATURES,
    segments_table=GOLD_CUSTOMER_SEGMENTS,
    as_of=RUN_AS_OF,
    model_run_id=SEGMENT_MODEL_RUN_ID,
)
print("segments:", json.dumps(seg_summary, default=str))

score_summary = run_batch_scoring(
    spark,
    sales_table=SILVER_SALES,
    returns_table=SILVER_RETURNS,
    segments_table=GOLD_CUSTOMER_SEGMENTS,
    scores_table=GOLD_CUSTOMER_SCORES,
    model_name=ML_PROPENSITY_MODEL,
    as_of=RUN_AS_OF,
)
print("scores:", score_summary["rows"], "rows, model version", score_summary["model_version"])

health = snapshot_health(
    {
        "customer_features": spark.table(ML_CUSTOMER_FEATURES),
        "customer_segments": spark.table(GOLD_CUSTOMER_SEGMENTS),
        "customer_scores": spark.table(GOLD_CUSTOMER_SCORES),
    },
    RUN_AS_OF,
)
print("health:", health)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Did the refresh reproduce Phase 3?

# COMMAND ----------

features_after = snapshot_rows(ML_CUSTOMER_FEATURES, AS_OF, ["computed_at"])
segments_after = snapshot_rows(GOLD_CUSTOMER_SEGMENTS, AS_OF, ["scored_at"])


def normalised(rows):
    """Sorted by customer, floats rounded to 6 decimals (Spark doesn't fix the order in which
    it adds up doubles, so the last bits of a sum can differ between runs)."""
    out = []
    for r in sorted(rows, key=lambda r: r["customer_id"]):
        out.append(tuple(round(v, 6) if isinstance(v, float) else v for v in r))
    return out


def same_rows(a, b):
    return normalised(a) == normalised(b)


print("features identical:", same_rows(features_before, features_after))
print("segments identical:", same_rows(segments_before, segments_after))
assert same_rows(features_before, features_after), "feature snapshot changed"
assert same_rows(segments_before, segments_after), "segment snapshot changed"
print("refresh reproduces Phase 3: OK")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results to paste into the chat
# MAGIC
# MAGIC The five summaries (dq_log, features, segments, scores line, health) and the two
# MAGIC "identical" lines.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Optional retrain + promote (6.4)
# MAGIC
# MAGIC The job has a **condition task**: only when the job parameter `retrain` is `true` does the
# MAGIC `retrain_model` task run (`src/orchestration/retrain.py`). The weekly schedule leaves it
# MAGIC `false`: retraining costs ~5 minutes of quota and, on unchanged data, can only reproduce
# MAGIC the current model.
# MAGIC
# MAGIC | Step | What | Why |
# MAGIC |---|---|---|
# MAGIC | plan | `plan_cutoffs(data start, data end)` | new data moves every cutoff forward: newest fully labelled windows |
# MAGIC | training set | `plan_changes` → build missing / re-labelled cutoffs, delete stale | incremental (a cutoff that was "test" becomes "validation" or "train" later); leakage checks re-run |
# MAGIC | skip | `training_fingerprint` vs the tag on registered versions | same data + seeded Optuna + deterministic LightGBM = same model; don't spend quota or clutter the registry |
# MAGIC | train | `train_challenger` | Phase 5 recipe unchanged (Optuna TPE, early stopping, refit with `best_iteration`) |
# MAGIC | register | `modeling.promote.register` | idempotent, tags `training_data_fingerprint`, `trigger = job` |
# MAGIC | decide | `promote_challenger` on the **test cutoff** | validation was used to tune the challenger; the newest labelled cutoff was used by neither model's selection |
# MAGIC
# MAGIC **Retraining triggers (interview point):** on a schedule (simple, wasteful when nothing
# MAGIC changed), on new data (what the fingerprint implements), or on monitoring signals (drift /
# MAGIC performance drop, Phase 7). In every case the **promotion rule**, not the retrain, decides
# MAGIC whether the model in production changes.
# MAGIC
# MAGIC **What to expect here:** v2 has no fingerprint tag (registered in Phase 5), so the first
# MAGIC run retrains. Same data + same seed → the challenger should equal the champion → gain 0
# MAGIC → **not promoted** (the rule needs +0.005 PR-AUC and a significant bootstrap gain). The
# MAGIC second run must **skip**. Both outcomes are the point: the automation is safe to run.
# MAGIC
# MAGIC `RUN_RETRAIN = True` for the first run (~5 min); set it to `False` once the results are
# MAGIC recorded.

# COMMAND ----------

RUN_RETRAIN = True

if RUN_RETRAIN:
    from common.tables import (
        ML_PROPENSITY_TRAINING_SET,
        PROPENSITY_EXPERIMENT_NAME,
        user_experiment_path,
    )
    from orchestration.retrain import RetrainConfig, retrain_and_promote

    retrain_args = dict(
        sales_table=SILVER_SALES,
        returns_table=SILVER_RETURNS,
        training_table=ML_PROPENSITY_TRAINING_SET,
        model_name=ML_PROPENSITY_MODEL,
        experiment_path=user_experiment_path(USER, PROPENSITY_EXPERIMENT_NAME),
        config=RetrainConfig(n_trials=40),
    )
    first = retrain_and_promote(spark, **retrain_args)
    print(
        "first run:",
        json.dumps({k: v for k, v in first.items() if k != "plan"}, indent=2, default=str),
    )

# COMMAND ----------

if RUN_RETRAIN:
    second = retrain_and_promote(spark, **retrain_args)
    print(
        "second run:",
        json.dumps({k: v for k, v in second.items() if k not in ("plan",)}, indent=2, default=str),
    )
    assert second["skipped"], "second run should skip: the data hasn't changed"

# COMMAND ----------

from modeling.promote import aliases_table

display(aliases_table(mlflow.MlflowClient(registry_uri="databricks-uc"), ML_PROPENSITY_MODEL))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results to paste into the chat
# MAGIC
# MAGIC Both run summaries and the versions table. Then set `RUN_RETRAIN = False`.
