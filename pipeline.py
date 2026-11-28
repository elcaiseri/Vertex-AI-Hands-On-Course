from google.cloud import aiplatform
from kfp import compiler, dsl
from kfp.dsl import Input, Metrics, Model, Output

from config import BUCKET, PROJECT_ID, REGION, SERVICE_ACCOUNT

BASE = "python:3.10"
SERVE_IMAGE = "us-docker.pkg.dev/vertex-ai/prediction/xgboost-cpu.2-1:latest"


@dsl.component(base_image=BASE, packages_to_install=["google-cloud-bigquery"])
def refresh_tables(project: str, cutoff: str):
    from google.cloud import bigquery

    bq = bigquery.Client(project=project)
    for name, op in [("train", "<"), ("test", ">=")]:
        bq.query(f"""CREATE OR REPLACE TABLE `{project}.claims.{name}` AS
                     SELECT * FROM `{project}.claims.claim_features`
                     WHERE service_date {op} '{cutoff}'""").result()


@dsl.component(
    base_image=BASE,
    packages_to_install=[
        "xgboost==2.1.4",
        "google-cloud-bigquery",
        "db-dtypes",
        "pandas",
        "scikit-learn",
    ],
)
def train_eval(
    project: str, max_depth: int, model: Output[Model], metrics: Output[Metrics]
) -> float:
    import json
    import os

    import xgboost as xgb
    from google.cloud import bigquery
    from sklearn.metrics import average_precision_score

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

    def encode(df):
        X = df[NUM].astype(float).copy()
        X["is_weekend"] = df["is_weekend"].astype(int)
        for c, vals in CATS.items():
            for v in vals:
                X[f"{c}={v}"] = (df[c] == v).astype(int)
        return X

    bq = bigquery.Client(project=project)
    tr = bq.query(f"SELECT * FROM `{project}.claims.train`").to_dataframe()
    te = bq.query(f"SELECT * FROM `{project}.claims.test`").to_dataframe()
    clf = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=max_depth,
        learning_rate=0.05,
        tree_method="hist",
        scale_pos_weight=(tr.is_fraud == 0).sum() / (tr.is_fraud == 1).sum(),
    )
    clf.fit(encode(tr).values, tr.is_fraud.values)
    pr_auc = float(
        average_precision_score(te.is_fraud, clf.predict_proba(encode(te).values)[:, 1])
    )
    metrics.log_metric("pr_auc", pr_auc)
    os.makedirs(model.path, exist_ok=True)
    clf.get_booster().save_model(os.path.join(model.path, "model.bst"))
    json.dump(
        {"features": list(encode(tr.head(1)).columns)},
        open(os.path.join(model.path, "meta.json"), "w"),
    )
    return pr_auc


@dsl.component(base_image=BASE, packages_to_install=["google-cloud-aiplatform"])
def register_model(
    project: str, region: str, serve_image: str, model: Input[Model]
) -> str:
    from google.cloud import aiplatform

    aiplatform.init(project=project, location=region)
    existing = aiplatform.Model.list(filter='display_name="fraud-xgb"')
    m = aiplatform.Model.upload(
        display_name="fraud-xgb",
        artifact_uri=model.uri,
        serving_container_image_uri=serve_image,
        parent_model=existing[0].resource_name if existing else None,
        version_aliases=["candidate"],
        labels={"use_case": "fwa"},
    )
    return m.resource_name


@dsl.pipeline(name="fraud-training-pipeline")
def fraud_pipeline(
    project: str,
    region: str,
    cutoff: str = "2026-06-01",
    max_depth: int = 6,
    serve_image: str = SERVE_IMAGE,
):
    refresh = refresh_tables(project=project, cutoff=cutoff)
    trained = train_eval(project=project, max_depth=max_depth).after(refresh)
    with dsl.If(
        trained.outputs["Output"] >= 0.5, name="quality-gate"
    ):  # only register good models
        register_model(
            project=project,
            region=region,
            serve_image=serve_image,
            model=trained.outputs["model"],
        )


if __name__ == "__main__":
    compiler.Compiler().compile(fraud_pipeline, "fraud_pipeline.yaml")
    aiplatform.init(project=PROJECT_ID, location=REGION)
    job = aiplatform.PipelineJob(
        display_name="fraud-pipeline",
        template_path="fraud_pipeline.yaml",
        pipeline_root=f"{BUCKET}/pipeline_root",
        parameter_values={"project": PROJECT_ID, "region": REGION},
        enable_caching=True,
    )
    job.submit(service_account=SERVICE_ACCOUNT)
