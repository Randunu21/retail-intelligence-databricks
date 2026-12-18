# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Job task · customer feature snapshot
# MAGIC
# MAGIC Resolves the run's scoring date ONCE and publishes it as the task value `as_of_date`;
# MAGIC the later tasks read `{{tasks.customer_features.values.as_of_date}}`, so every table in a
# MAGIC run describes the same date.
# MAGIC
# MAGIC Parameter: `as_of` (`YYYY-MM-DD`; empty = the day after the last sale). Replaces that
# MAGIC snapshot in `retail.ml.customer_features` after the reconciliation checks pass.

# COMMAND ----------

import sys
from pathlib import Path

SRC_DIR = str(Path.cwd().parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# COMMAND ----------

import json

from common.tables import ML_CUSTOMER_FEATURES, SILVER_RETURNS, SILVER_SALES
from orchestration.tasks import refresh_customer_features

dbutils.widgets.text("as_of", "")
AS_OF = dbutils.widgets.get("as_of").strip() or None

summary = refresh_customer_features(
    spark,
    sales_table=SILVER_SALES,
    returns_table=SILVER_RETURNS,
    features_table=ML_CUSTOMER_FEATURES,
    as_of=AS_OF,
)
print(json.dumps(summary, indent=2, default=str))

# COMMAND ----------

dbutils.jobs.taskValues.set(key="as_of_date", value=summary["as_of_date"])
dbutils.notebook.exit(json.dumps(summary, default=str))
