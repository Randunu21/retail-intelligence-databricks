# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Job task · monitoring (placeholder until Phase 7)
# MAGIC
# MAGIC For now: features, segments and scores must all have the same, non-zero number of rows
# MAGIC for the run's `as_of` date (`orchestration.tasks.snapshot_health`). Phase 7 replaces this
# MAGIC with drift (PSI), segment migration and model-performance checks.
# MAGIC
# MAGIC Parameter: `as_of` (required; from the features task).

# COMMAND ----------

import sys
from pathlib import Path

SRC_DIR = str(Path.cwd().parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# COMMAND ----------

import json

from common.tables import GOLD_CUSTOMER_SCORES, GOLD_CUSTOMER_SEGMENTS, ML_CUSTOMER_FEATURES
from orchestration.tasks import snapshot_health

dbutils.widgets.text("as_of", "")
AS_OF = dbutils.widgets.get("as_of").strip()
if not AS_OF:
    raise ValueError("as_of is required (the job passes the features task's as_of_date)")

summary = snapshot_health(
    {
        "customer_features": spark.table(ML_CUSTOMER_FEATURES),
        "customer_segments": spark.table(GOLD_CUSTOMER_SEGMENTS),
        "customer_scores": spark.table(GOLD_CUSTOMER_SCORES),
    },
    AS_OF,
)
print(json.dumps(summary, indent=2, default=str))
dbutils.notebook.exit(json.dumps(summary, default=str))
