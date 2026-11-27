"""batch_predict.py: Module 3, step 4. Score the whole test set with batch prediction.

Usage:
  python batch_predict.py

Writes instances to Cloud Storage, runs a batch prediction job on the champion
model (no endpoint needed), joins the scores back to claim_id and loads them
into BigQuery as claims.test_scores (claim_id, is_fraud, fraud_score).
Needs config.py (Module 0) and the fraud-xgb model registered (register.py).
"""

import json

import pandas as pd
from google.cloud import aiplatform, bigquery, storage

from config import BUCKET, PROJECT_ID, REGION, SERVICE_ACCOUNT

MODEL_NAME = "fraud-xgb"
BUCKET_NAME = BUCKET.replace("gs://", "")
META_BLOB = "runs/fraud-xgb-v1/meta.json"  # feature order, written by train.py
INPUT_BLOB = "batch/test_instances.jsonl"
OUTPUT_PREFIX = f"{BUCKET}/batch/output"

# Same encoding as train.py (kept here so this script runs on its own)
CATS = {
    "provider_type": ["hospital", "clinic", "pharmacy", "lab"],
    "diagnosis_group": [
        "respiratory",
        "cardio",
        "diabetes",
        "musculoskeletal",
        "maternity",
        "dental",
        "other",
    ],
}
NUM = [
    "member_age",
    "n_procedures",
    "claim_amount",
    "days_since_policy_start",
    "amount_per_procedure",
    "member_claims_prev_30d",
    "provider_avg_amount",
    "amount_vs_type_avg",
    "same_amount_repeats",
]


def encode(df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUM].astype(float).copy()
    X["is_weekend"] = df["is_weekend"].astype(int)
    for col, vals in CATS.items():
        for v in vals:
            X[f"{col}={v}"] = (df[col] == v).astype(int)
    return X


def key(instance: list) -> str:
    """Output files are split and reordered, so match each score back by its input row.
    Identical rows always get identical scores, so this join is exact."""
    return json.dumps([round(float(v), 6) for v in instance])


def main() -> None:
    aiplatform.init(project=PROJECT_ID, location=REGION, staging_bucket=BUCKET)
    bq = bigquery.Client(project=PROJECT_ID)
    bucket = storage.Client(project=PROJECT_ID).bucket(BUCKET_NAME)

    # 1. Encode the test set in training column order
    features = json.loads(bucket.blob(META_BLOB).download_as_text())["features"]
    test = bq.query(f"SELECT * FROM `{PROJECT_ID}.claims.test`").to_dataframe()
    rows = encode(test)[features].values.tolist()

    # 2. Upload one JSON list per line (what the prebuilt XGBoost container expects)
    bucket.blob(INPUT_BLOB).upload_from_string(
        "\n".join(json.dumps(r) for r in rows) + "\n", content_type="application/jsonl"
    )
    print(f"Uploaded {len(rows):,} instances to {BUCKET}/{INPUT_BLOB}")

    # 3. Run the batch job on the champion version (blocks until done, ~15-25 min)
    models = aiplatform.Model.list(filter=f'display_name="{MODEL_NAME}"')
    if not models:
        raise SystemExit(
            f"No '{MODEL_NAME}' model in the registry. Run register.py first."
        )
    model = aiplatform.Model(f"{models[0].resource_name}@champion")
    job = aiplatform.BatchPredictionJob.create(
        job_display_name="fraud-batch-test",
        model_name=model.resource_name,
        instances_format="jsonl",
        predictions_format="jsonl",
        gcs_source=f"{BUCKET}/{INPUT_BLOB}",
        gcs_destination_prefix=OUTPUT_PREFIX,
        machine_type="n1-standard-4",
        starting_replica_count=1,
        max_replica_count=2,
        service_account=SERVICE_ACCOUNT,
        sync=True,
    )
    out_dir = job.output_info.gcs_output_directory
    print("Job finished:", job.state.name, "->", out_dir)

    # 4. Read prediction.results-* files and map each input row to its score
    scores = {}
    for blob in bucket.list_blobs(prefix=out_dir.replace(f"gs://{BUCKET_NAME}/", "")):
        if not blob.name.rsplit("/", 1)[-1].startswith("prediction.results"):
            continue
        for line in blob.download_as_text().splitlines():
            rec = json.loads(line)
            p = rec["prediction"]
            scores[key(rec["instance"])] = float(p[0] if isinstance(p, list) else p)
    test["fraud_score"] = [scores.get(key(r)) for r in rows]
    missing = int(test["fraud_score"].isna().sum())

    # 5. Load scores into BigQuery and report the metric investigators care about
    out = test[["claim_id", "is_fraud", "fraud_score"]]
    bq.load_table_from_dataframe(
        out,
        f"{PROJECT_ID}.claims.test_scores",
        job_config=bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE"),
    ).result()
    k = max(1, int(len(out) * 0.01))
    precision = out.nlargest(k, "fraud_score")["is_fraud"].mean()
    print(f"Wrote {len(out):,} scores to claims.test_scores ({missing} unmatched).")
    print(f"Precision at top 1% ({k} claims): {precision:.2f}")


if __name__ == "__main__":
    main()
