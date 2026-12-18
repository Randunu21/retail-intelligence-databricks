# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Job task · customer segment refresh
# MAGIC
# MAGIC Scores the `as_of` feature snapshot with the **recorded** Phase 3 model (centres +
# MAGIC preprocessing parameters from its MLflow run, no refit), checks that the segment names
# MAGIC still fit the centre profiles, adds the action groups and replaces that snapshot in
# MAGIC `retail.gold.customer_segments`.
# MAGIC
# MAGIC Parameters: `as_of` (required; from the features task), `segment_model_run_id`.

# COMMAND ----------

import sys
from pathlib import Path

SRC_DIR = str(Path.cwd().parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# COMMAND ----------

import json

from common.tables import GOLD_CUSTOMER_SEGMENTS, ML_CUSTOMER_FEATURES
from orchestration.tasks import refresh_customer_segments

dbutils.widgets.text("as_of", "")
dbutils.widgets.text("segment_model_run_id", "")
AS_OF = dbutils.widgets.get("as_of").strip()
RUN_ID = dbutils.widgets.get("segment_model_run_id").strip()
if not AS_OF:
    raise ValueError("as_of is required (the job passes the features task's as_of_date)")

summary = refresh_customer_segments(
    spark,
    features_table=ML_CUSTOMER_FEATURES,
    segments_table=GOLD_CUSTOMER_SEGMENTS,
    as_of=AS_OF,
    model_run_id=RUN_ID,
)
print(json.dumps(summary, indent=2, default=str))
dbutils.notebook.exit(json.dumps(summary, default=str))
