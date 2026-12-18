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
# MAGIC | 3 | Job entry points (later step) | 6.3 |
# MAGIC
# MAGIC The job itself runs thin notebooks in `jobs/`; all logic is in `src/` (unit-tested). This
# MAGIC notebook runs the same functions step by step and explains the decisions.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Install LightGBM
# MAGIC
# MAGIC The champion (v2) is a LightGBM model. Loading its pickle needs `lightgbm` importable;
# MAGIC serverless doesn't ship it. Same version line as training (4.7, recorded in Phase 5).

# COMMAND ----------

# MAGIC %pip install --quiet "lightgbm>=4.7,<4.8"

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
    ML_PROPENSITY_MODEL,
    SILVER_RETURNS,
    SILVER_SALES,
)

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
