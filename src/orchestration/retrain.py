"""Optional job task (Phase 6): retrain the propensity model and let the promotion rule decide.

Runs only when the job parameter `retrain` is `true` (a condition task in the DAG). Steps:

1. **Plan from the current data end** (`plan_cutoffs`): when new data arrives the cutoffs move
   forward, so training always uses the newest fully labelled windows.
2. **Refresh the training set incrementally**: build only cutoffs that are missing or whose
   split changed (a cutoff that was "validation" becomes "train" once newer data arrives);
   delete cutoffs that are no longer in the plan. Leakage rules are re-checked
   (`validate_plan`, `check_training_set`).
3. **Skip if nothing changed**: the training data fingerprint (rows, positives and feature
   sums per cutoff) is stored as a tag on every registered version. If a version was already
   trained on exactly this data, retraining would only reproduce it (Optuna seed + LightGBM
   `deterministic=True`), so the task stops unless `force` is set.
4. **Same recipe as Phase 5**: Optuna TPE on validation PR-AUC with early stopping, refit with
   `best_iteration` trees, logged with signature + `pyfunc_predict_fn="predict_proba"`.
5. **Register + promote** with `modeling.promote` (idempotent registration, `PromotionRule()`
   defaults). The decision is made on the **test cutoff (newest fully labelled window)**:
   validation took part in the challenger's tuning, so judging it there would favour it; the
   newest cutoff was used by neither model's selection.

`plan_changes`, `training_fingerprint`, `version_with_fingerprint` and `train_challenger` are
unit-tested; `retrain_and_promote` wires them to Spark, MLflow and the registry.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from modeling.build_training_set import (
    LABEL_COLUMN,
    MODEL_FEATURES,
    SplitPlan,
    build_snapshot,
    check_training_set,
    plan_cutoffs,
    stale_cutoffs_sql,
    write_training_snapshot,
)
from modeling.dataset import Split, split_frames, to_pandas
from modeling.evaluation import evaluate, prefixed
from modeling.lgbm import (
    EARLY_STOPPING_ROUNDS,
    MAX_ROUNDS,
    N_THREADS,
    SEED,
    positive_proba,
    refit_final,
    trials_frame,
    tune,
)
from modeling.promote import PromotionRule, _full_versions, promote_challenger, register
from orchestration.tasks import TaskCheckError
from scoring.batch_score import data_start, resolve_as_of

FINGERPRINT_TAG = "training_data_fingerprint"


@dataclass(frozen=True)
class RetrainConfig:
    n_trials: int = 40  # as in Phase 5, so the same data reproduces the same model
    seed: int = SEED
    timeout_s: float | None = None
    rule: PromotionRule = field(default_factory=PromotionRule)


# ----------------------------------------------------------------------------- training set


def plan_changes(
    plan: SplitPlan, existing: Mapping[date, str]
) -> tuple[list[tuple[date, str]], list[date]]:
    """(cutoffs to build, cutoffs to delete) given {cutoff: split} already in the table."""
    wanted = dict(plan.cutoffs())
    build = [(c, s) for c, s in plan.cutoffs() if existing.get(c) != s]
    delete = sorted(c for c in existing if c not in wanted)
    return build, delete


def existing_cutoffs(training_set: DataFrame) -> dict[date, str]:
    rows = training_set.select("cutoff_date", "split").distinct().collect()
    return {r["cutoff_date"]: r["split"] for r in rows}


def training_fingerprint(training_set: DataFrame, features=MODEL_FEATURES) -> str:
    """sha256 of (cutoff, split, rows, positives, rounded feature sums) per cutoff.

    Changes whenever a row, label or feature value changes; doesn't depend on row order or
    on `built_at`. Rounded to 4 decimals so the order of floating-point sums doesn't matter.
    """
    aggs = [
        F.count(F.lit(1)).alias("rows"),
        F.sum(F.col(LABEL_COLUMN)).alias("positives"),
        *[F.round(F.sum(F.col(f).cast("double")), 4).alias(f) for f in features],
    ]
    rows = training_set.groupBy("cutoff_date", "split").agg(*aggs).orderBy("cutoff_date").collect()
    payload = [
        [
            str(r["cutoff_date"]),
            r["split"],
            *[r[c] for c in r.asDict() if c not in ("cutoff_date", "split")],
        ]
        for r in rows
    ]
    return hashlib.sha256(json.dumps(payload, default=str).encode()).hexdigest()[:16]


def assert_training_set_ok(checks: Mapping) -> dict:
    """Fail on any structural / leakage problem reported by `check_training_set`."""
    problems = [
        f"{k} = {checks[k]}"
        for k in ("duplicate_keys", "null_labels", "bad_labels", "purchases_on_or_after_cutoff")
        if checks[k]
    ]
    if checks["min_recency_days"] is not None and checks["min_recency_days"] < 1:
        problems.append(f"min_recency_days = {checks['min_recency_days']}")
    if problems:
        raise TaskCheckError("training set: " + "; ".join(problems))
    return dict(checks)


def refresh_training_set(
    spark: SparkSession,
    sales: DataFrame,
    returns: DataFrame,
    table: str,
    plan: SplitPlan,
    start: date | str,
) -> dict:
    """Build missing / re-labelled cutoffs, delete stale ones, re-check. Returns a summary."""
    existing = existing_cutoffs(spark.table(table)) if spark.catalog.tableExists(table) else {}
    build, delete = plan_changes(plan, existing)
    for cutoff, split in build:
        snap = build_snapshot(sales, returns, cutoff, split, start, plan.horizon_days)
        write_training_snapshot(snap, table, cutoff)
    if delete:
        spark.sql(stale_cutoffs_sql(table, plan))
    checks = assert_training_set_ok(check_training_set(spark.table(table)))
    return {
        "built": [f"{c} ({s})" for c, s in build],
        "deleted": [str(c) for c in delete],
        "checks": checks,
    }


# ----------------------------------------------------------------------------- registry


def version_with_fingerprint(client, name: str, fingerprint: str) -> str | None:
    """Newest registered version trained on exactly this data (tag FINGERPRINT_TAG)."""
    hits = [
        int(v.version)
        for v in _full_versions(client, name)
        if (getattr(v, "tags", None) or {}).get(FINGERPRINT_TAG) == fingerprint
    ]
    return str(max(hits)) if hits else None


# ----------------------------------------------------------------------------- model


@dataclass
class Challenger:
    model: object
    best_params: dict
    best_iteration: int
    best_value: float
    refit_gap: float
    trials: object  # pandas DataFrame
    train_metrics: dict
    validation_metrics: dict
    tuning_seconds: float


def train_challenger(
    train: Split, val: Split, config: RetrainConfig = RetrainConfig()
) -> Challenger:
    """Phase 5 recipe: tune on validation PR-AUC, refit with best_iteration trees, verify."""
    t0 = time.perf_counter()
    study = tune(
        train.X,
        train.y,
        val.X,
        val.y,
        n_trials=config.n_trials,
        timeout=config.timeout_s,
        seed=config.seed,
    )
    tuning_seconds = round(time.perf_counter() - t0, 1)
    best_params = dict(study.best_params)
    best_iteration = int(study.best_trial.user_attrs["best_iteration"])
    model = refit_final(best_params, best_iteration, train.X, train.y)
    ev_train = evaluate(train.y, positive_proba(model, train.X))["metrics"]
    ev_val = evaluate(val.y, positive_proba(model, val.X))["metrics"]
    refit_gap = abs(ev_val["pr_auc"] - study.best_value)
    if refit_gap > 1e-6:
        raise RuntimeError(f"refit doesn't reproduce the best trial (diff {refit_gap})")
    return Challenger(
        model,
        best_params,
        best_iteration,
        float(study.best_value),
        refit_gap,
        trials_frame(study),
        ev_train,
        ev_val,
        tuning_seconds,
    )


# ----------------------------------------------------------------------------- end to end


def retrain_and_promote(
    spark: SparkSession,
    *,
    sales_table: str,
    returns_table: str,
    training_table: str,
    model_name: str,
    experiment_path: str,
    config: RetrainConfig = RetrainConfig(),
    force: bool = False,
    client=None,
) -> dict:
    import lightgbm as lgb
    import mlflow
    from mlflow.models import infer_signature

    if client is None:
        client = mlflow.MlflowClient(registry_uri="databricks-uc")
    sales, returns = spark.table(sales_table), spark.table(returns_table)
    start, end = data_start(sales), resolve_as_of(sales)
    plan = plan_cutoffs(start, end)
    refresh = refresh_training_set(spark, sales, returns, training_table, plan, start)

    training_set = spark.table(training_table)
    fingerprint = training_fingerprint(training_set)
    summary = {
        "plan": plan.to_dict(),
        "training_set": refresh,
        "fingerprint": fingerprint,
    }
    same = version_with_fingerprint(client, model_name, fingerprint)
    if same is not None and not force:
        return {**summary, "skipped": True, "reason": f"v{same} was trained on this exact data"}

    splits = split_frames(to_pandas(training_set))
    train, val, test = splits["train"], splits["validation"], splits["test"]
    mlflow.set_experiment(experiment_path)
    with mlflow.start_run(run_name="retrain_job") as run:
        mlflow.set_tags(
            {
                "phase": "6",
                "kind": "model",
                "model_type": "lightgbm",
                "trigger": "job",
                FINGERPRINT_TAG: fingerprint,
                "selection_metric": "validation_pr_auc",
            }
        )
        ch = train_challenger(train, val, config)
        example = train.X.dropna().head(5)
        info = mlflow.sklearn.log_model(
            ch.model,
            name="model",
            signature=infer_signature(example, ch.model.predict_proba(example)),
            input_example=example,
            pyfunc_predict_fn="predict_proba",
            extra_pip_requirements=[f"lightgbm=={lgb.__version__}"],
        )
        mlflow.log_params(
            {
                **ch.best_params,
                "n_estimators": ch.best_iteration,
                "n_trials": config.n_trials,
                "max_rounds": MAX_ROUNDS,
                "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
                "seed": config.seed,
                "n_threads": N_THREADS,
            }
        )
        test_metrics = evaluate(test.y, positive_proba(ch.model, test.X))["metrics"]
        mlflow.log_metrics(
            {
                **prefixed(ch.train_metrics, "train"),
                **prefixed(ch.validation_metrics, "validation"),
                **prefixed(test_metrics, "test"),
                "tuning_seconds": ch.tuning_seconds,
                "refit_gap": ch.refit_gap,
            }
        )
        mlflow.log_dict(
            {
                "plan": plan.to_dict(),
                "training_set": refresh,
                "trials": json.loads(ch.trials.to_json(orient="records")),
            },
            "retrain/inputs.json",
        )

        version, created = register(
            client,
            info.model_uri,
            model_name,
            run.info.run_id,
            tags={
                "model_type": "lightgbm",
                FINGERPRINT_TAG: fingerprint,
                "validation_pr_auc": f"{ch.validation_metrics['pr_auc']:.4f}",
                "test_pr_auc": f"{test_metrics['pr_auc']:.4f}",
                "n_features": str(len(MODEL_FEATURES)),
                "trigger": "job",
            },
            description="LightGBM retrained by the Phase 6 job (Optuna TPE, same recipe as Phase 5).",
        )
        decision = promote_challenger(
            client,
            model_name,
            version,
            test.X,
            test.y,
            config.rule,
            evaluated_on=f"test {plan.test_cutoff} (newest fully labelled cutoff)",
        )
        mlflow.log_dict(decision.to_dict(), "retrain/promotion.json")
        mlflow.set_tag("promoted", str(decision.promote).lower())

    return {
        **summary,
        "skipped": False,
        "run_id": run.info.run_id,
        "version": version,
        "created": created,
        "validation_pr_auc": ch.validation_metrics["pr_auc"],
        "test_pr_auc": test_metrics["pr_auc"],
        "promote": decision.promote,
        "reason": decision.reason,
        "checks": decision.checks,
    }
