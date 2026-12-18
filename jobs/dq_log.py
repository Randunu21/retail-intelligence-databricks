# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Job task · data-quality log
# MAGIC
# MAGIC Runs after the pipeline task. Rebuilds `retail.silver.dq_log` from the pipeline event log
# MAGIC (`orchestration.tasks.refresh_dq_log`, same logic as notebook 01 §3). No parameters.

# COMMAND ----------

import sys
from pathlib import Path

SRC_DIR = str(Path.cwd().parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# COMMAND ----------

import json

from common.tables import PIPELINE_EVENT_LOG, SILVER_DQ_LOG
from orchestration.tasks import refresh_dq_log

summary = refresh_dq_log(spark, event_log_table=PIPELINE_EVENT_LOG, dq_table=SILVER_DQ_LOG)
print(json.dumps(summary, indent=2, default=str))
dbutils.notebook.exit(json.dumps(summary, default=str))
