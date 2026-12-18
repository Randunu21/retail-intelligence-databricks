# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Job task · retrain + promote (optional)
# MAGIC
# MAGIC Runs only when the job parameter `retrain` is `true` (condition task). Logic in
# MAGIC `src/orchestration/retrain.py`: plan cutoffs from the data end, refresh the training set
# MAGIC incrementally, skip if a version was already trained on this exact data, otherwise tune
# MAGIC + refit (Phase 5 recipe), register, and let the promotion rule decide on the newest fully
# MAGIC labelled cutoff.
# MAGIC
# MAGIC Parameters: `n_trials` (default 40, as in Phase 5), `force` (`true` = retrain even if
# MAGIC the data is unchanged).

# COMMAND ----------

# MAGIC %pip install --quiet "lightgbm>=4.7,<4.8" "optuna>=5.1,<5.2"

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
    ML_PROPENSITY_MODEL,
    ML_PROPENSITY_TRAINING_SET,
    PROPENSITY_EXPERIMENT_NAME,
    SILVER_RETURNS,
    SILVER_SALES,
    user_experiment_path,
)
from orchestration.retrain import RetrainConfig, retrain_and_promote

dbutils.widgets.text("n_trials", "40")
dbutils.widgets.text("force", "false")
N_TRIALS = int(dbutils.widgets.get("n_trials") or 40)
FORCE = dbutils.widgets.get("force").strip().lower() == "true"

mlflow.set_registry_uri("databricks-uc")
user = spark.sql("SELECT current_user() AS u").first()["u"]

summary = retrain_and_promote(
    spark,
    sales_table=SILVER_SALES,
    returns_table=SILVER_RETURNS,
    training_table=ML_PROPENSITY_TRAINING_SET,
    model_name=ML_PROPENSITY_MODEL,
    experiment_path=user_experiment_path(user, PROPENSITY_EXPERIMENT_NAME),
    config=RetrainConfig(n_trials=N_TRIALS),
    force=FORCE,
)
print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=2, default=str))

# COMMAND ----------

dbutils.jobs.taskValues.set(key="promoted", value=bool(summary.get("promote", False)))
dbutils.notebook.exit(json.dumps({k: v for k, v in summary.items() if k != "plan"}, default=str))
