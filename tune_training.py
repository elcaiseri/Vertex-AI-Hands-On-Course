"""Run eight Vertex AI tuning trials: python tune_training.py"""

import argparse
import json
import os
from datetime import date
from pathlib import Path
from uuid import uuid4

from google.cloud import aiplatform

EXPERIMENT = "claims-fraud-xgb"
TRAIN_IMAGE = "us-docker.pkg.dev/vertex-ai/training/tf-cpu.2-17.py310:latest"
VALIDATION_START = date(2026, 5, 1)
TEST_START = date(2026, 6, 1)
TREES = 400
NUMERIC_FEATURES = [
    "member_age", "n_procedures", "claim_amount", "days_since_policy_start",
    "amount_per_procedure", "member_claims_prev_30d", "provider_avg_amount",
    "amount_vs_type_avg", "same_amount_repeats",
]
CATEGORIES = {
    "provider_type": ["hospital", "clinic", "pharmacy", "lab"],
    "diagnosis_group": [
        "respiratory", "cardio", "diabetes", "maternity", "musculoskeletal", "dental", "other"
    ],
}


def load_claims(project, dataset):
    from google.cloud import bigquery

    # End every history window yesterday: the CSV has dates but no arrival times.
    sql = f"""
        SELECT claim_id, service_date, is_fraud, member_age, n_procedures, claim_amount,
               provider_type, diagnosis_group,
               DATE_DIFF(service_date, policy_start, DAY) AS days_since_policy_start,
               EXTRACT(DAYOFWEEK FROM service_date) IN (6, 7) AS is_weekend,
               SAFE_DIVIDE(claim_amount, n_procedures) AS amount_per_procedure,
               COUNT(*) OVER member_month AS member_claims_prev_30d,
               AVG(claim_amount) OVER provider_history AS provider_avg_amount,
               SAFE_DIVIDE(claim_amount, AVG(claim_amount) OVER type_history) AS amount_vs_type_avg,
               COUNT(*) OVER repeat_history AS same_amount_repeats
        FROM `{project}.{dataset}.raw_claims`
        WHERE service_date < @test_start
        WINDOW
          member_month AS (PARTITION BY member_id ORDER BY UNIX_DATE(service_date)
                           RANGE BETWEEN 30 PRECEDING AND 1 PRECEDING),
          provider_history AS (PARTITION BY provider_id ORDER BY UNIX_DATE(service_date)
                               RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
          type_history AS (PARTITION BY provider_type ORDER BY UNIX_DATE(service_date)
                           RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
          repeat_history AS (PARTITION BY member_id, provider_id, ROUND(claim_amount)
                             ORDER BY UNIX_DATE(service_date)
                             RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        ORDER BY service_date, claim_id
    """
    options = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter("test_start", "DATE", TEST_START)
    ])
    return bigquery.Client(project=project).query(sql, job_config=options).to_dataframe(
        create_bqstorage_client=False
    )


def fit_and_score(claims, depth, rate):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score
    from xgboost import XGBClassifier

    features = claims[NUMERIC_FEATURES].astype(float).copy()
    features["is_weekend"] = claims["is_weekend"].astype(int)
    for column, categories in CATEGORIES.items():
        for category in categories:
            features[f"{column}={category}"] = claims[column].eq(category).astype(int)

    dates = pd.to_datetime(claims["service_date"]).dt.date
    training = dates < VALIDATION_START
    validation = (dates >= VALIDATION_START) & (dates < TEST_START)
    labels = claims["is_fraud"].astype(int)
    y_train, y_val = labels[training], labels[validation]
    if set(y_train.unique()) != {0, 1} or set(y_val.unique()) != {0, 1}:
        raise ValueError("Training and May validation must each contain both 0 and 1 labels.")

    model = XGBClassifier(
        n_estimators=TREES, max_depth=depth, learning_rate=rate, tree_method="hist",
        eval_metric="aucpr", scale_pos_weight=(y_train == 0).sum() / y_train.sum(),
        random_state=42, n_jobs=4,
    )
    model.fit(features[training].to_numpy(), y_train.to_numpy())
    scores = model.predict_proba(features[validation].to_numpy())[:, 1]
    k = max(1, len(scores) // 100)
    # Stable sorting breaks score ties in service-date / claim-ID order.
    reviewed = y_val.to_numpy()[np.argsort(-scores, kind="stable")[:k]]
    metrics = {
        "pr_auc": float(average_precision_score(y_val, scores)),
        "roc_auc": float(roc_auc_score(y_val, scores)),
        "precision_at_top1pct": float(reviewed.mean()),
        "recall_at_top1pct": float(reviewed.sum() / y_val.sum()),
        "validation_fraud_rate": float(y_val.mean()),
    }
    return model, list(features.columns), metrics


def run_trial(args):
    import hypertune
    from google.cloud import storage

    # Vertex gives each tuning trial its own .../<trial_id>/model/ directory.
    model_uri = os.environ["AIP_MODEL_DIR"].rstrip("/")
    trial_id = model_uri.split("/")[-2]
    run_name = f"{args.study}-trial-{trial_id}-{uuid4().hex[:6]}"
    aiplatform.init(project=args.project, location=args.region,
                    experiment=EXPERIMENT, experiment_tensorboard=False)
    with aiplatform.start_run(run_name):
        aiplatform.log_params({
            "max_depth": args.max_depth, "learning_rate": args.learning_rate,
            "n_estimators": TREES, "validation_start": VALIDATION_START.isoformat(),
            "test_start": TEST_START.isoformat(), "study": args.study, "trial_id": trial_id,
            "model_uri": model_uri + "/model.bst",
        })
        claims = load_claims(args.project, args.dataset)
        model, columns, metrics = fit_and_score(claims, args.max_depth, args.learning_rate)
        client = storage.Client(project=args.project)
        model_blob = storage.Blob.from_string(model_uri + "/model.bst", client=client)
        model_blob.upload_from_string(bytes(model.get_booster().save_raw(raw_format="ubj")))
        metadata = storage.Blob.from_string(model_uri + "/meta.json", client=client)
        metadata.upload_from_string(json.dumps({"features": columns, "metrics": metrics}),
                                    content_type="application/json")
        aiplatform.log_metrics(metrics)
        print(json.dumps({"run": run_name, **metrics}), flush=True)
        hypertune.HyperTune().report_hyperparameter_tuning_metric(
            hyperparameter_metric_tag="pr_auc", metric_value=metrics["pr_auc"], global_step=TREES
        )


def submit():
    from google.cloud.aiplatform import hyperparameter_tuning as hpt
    from config import BQ_DATASET, BUCKET, PROJECT_ID, REGION, SERVICE_ACCOUNT

    study = f"fraud-xgb-{uuid4().hex[:10]}"
    aiplatform.init(project=PROJECT_ID, location=REGION, staging_bucket=BUCKET,
                    experiment=EXPERIMENT, experiment_tensorboard=False)
    worker = aiplatform.CustomJob.from_local_script(
        display_name=study, script_path=str(Path(__file__).resolve()), container_uri=TRAIN_IMAGE,
        args=["--trial", "--project", PROJECT_ID, "--dataset", BQ_DATASET,
              "--region", REGION, "--study", study],
        requirements=["xgboost==2.1.4", "google-cloud-bigquery[pandas]", "google-cloud-storage",
                      "google-cloud-aiplatform", "scikit-learn", "cloudml-hypertune"],
        machine_type="n1-standard-4", replica_count=1, base_output_dir=f"{BUCKET}/runs/{study}",
    )
    tuner = aiplatform.HyperparameterTuningJob(
        display_name=study, custom_job=worker, metric_spec={"pr_auc": "maximize"},
        parameter_spec={
            "max_depth": hpt.IntegerParameterSpec(min=3, max=10, scale="linear"),
            "learning_rate": hpt.DoubleParameterSpec(min=0.01, max=0.3, scale="log"),
        },
        max_trial_count=8, parallel_trial_count=2,
    )
    print(f"Submitting {study}. Compare runs in Experiments > {EXPERIMENT}.", flush=True)
    tuner.run(service_account=SERVICE_ACCOUNT)
    completed = [
        (metric.value, trial) for trial in tuner.trials
        if trial.state.name == "SUCCEEDED"
        for metric in trial.final_measurement.metrics if metric.metric_id == "pr_auc"
    ]
    if not completed:
        raise RuntimeError("No successful trial reported pr_auc. Check the trial logs.")
    score, best = max(completed, key=lambda item: item[0])
    print(json.dumps({"best_trial": best.id, "validation_pr_auc": score,
                      "parameters": {p.parameter_id: p.value for p in best.parameters}}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--project", help=argparse.SUPPRESS)
    parser.add_argument("--dataset", help=argparse.SUPPRESS)
    parser.add_argument("--region", help=argparse.SUPPRESS)
    parser.add_argument("--study", help=argparse.SUPPRESS)
    parser.add_argument("--max_depth", type=int, default=6, help=argparse.SUPPRESS)
    parser.add_argument("--learning_rate", type=float, default=0.05, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.trial:
        run_trial(args)
    else:
        submit()
