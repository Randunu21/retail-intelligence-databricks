# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Job task · batch scoring
# MAGIC
# MAGIC Thin entry point for the `batch_score` task of the Phase 6 job. All logic is in
# MAGIC `src/scoring/batch_score.py` (unit-tested); `notebooks/06_orchestration.py` explains it.
# MAGIC
# MAGIC Parameters (job parameters arrive as widgets):
# MAGIC - `as_of`: scoring date `YYYY-MM-DD`; empty = the day after the last sale
# MAGIC - `model_alias`: registry alias to score with (default `champion`)
# MAGIC
# MAGIC Writes `retail.gold.customer_scores` (replaces the `as_of` snapshot only) and publishes
# MAGIC `as_of_date` / `model_version` as task values for the downstream monitoring task.

# COMMAND ----------

# MAGIC %pip install --quiet "lightgbm>=4.7,<4.8"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
from pathlib import Path

SRC_DIR = str(Path.cwd().parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# COMMAND ----------

import json

import mlflow

from common.tables import (
    CHAMPION_ALIAS,
    GOLD_CUSTOMER_SCORES,
    GOLD_CUSTOMER_SEGMENTS,
    ML_PROPENSITY_MODEL,
    SILVER_RETURNS,
    SILVER_SALES,
)
from scoring.batch_score import run_batch_scoring

dbutils.widgets.text("as_of", "")
dbutils.widgets.text("model_alias", CHAMPION_ALIAS)
AS_OF = dbutils.widgets.get("as_of").strip() or None
ALIAS = dbutils.widgets.get("model_alias").strip() or CHAMPION_ALIAS

mlflow.set_registry_uri("databricks-uc")

summary = run_batch_scoring(
    spark,
    sales_table=SILVER_SALES,
    returns_table=SILVER_RETURNS,
    segments_table=GOLD_CUSTOMER_SEGMENTS,
    scores_table=GOLD_CUSTOMER_SCORES,
    model_name=ML_PROPENSITY_MODEL,
    alias=ALIAS,
    as_of=AS_OF,
)
print(json.dumps(summary, indent=2, default=str))

# COMMAND ----------

dbutils.jobs.taskValues.set(key="as_of_date", value=summary["as_of_date"])
dbutils.jobs.taskValues.set(key="model_version", value=summary["model_version"])
dbutils.notebook.exit(json.dumps(summary, default=str))
