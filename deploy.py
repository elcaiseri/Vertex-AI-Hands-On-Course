"""deploy.py: Module 3. Deploy the champion fraud model, test it, then clean up.

Usage:
  python deploy.py deploy     # create or reuse the endpoint, deploy the champion model (~10-15 min)
  python deploy.py predict    # score one high-risk and one normal claim
  python deploy.py undeploy   # undeploy and delete the endpoint (stops hourly billing)

Needs config.py (Module 0), and train.py + register.py already run (Modules 2-3).
"""

import argparse
import json

from google.cloud import aiplatform, storage

from config import BUCKET, PROJECT_ID, REGION, SERVICE_ACCOUNT

MODEL_NAME = "fraud-xgb"
ENDPOINT_NAME = "fraud-endpoint"
META_BLOB = "runs/fraud-xgb-v1/meta.json"  # feature order, written by train.py

aiplatform.init(project=PROJECT_ID, location=REGION, staging_bucket=BUCKET)


def get_champion() -> aiplatform.Model:
    """The registered model version that carries the 'champion' alias."""
    models = aiplatform.Model.list(filter=f'display_name="{MODEL_NAME}"')
    if not models:
        raise SystemExit(
            f"No '{MODEL_NAME}' model in the registry. Run register.py first."
        )
    return aiplatform.Model(f"{models[0].resource_name}@champion")


def get_endpoint(create: bool = False) -> aiplatform.Endpoint:
    endpoints = aiplatform.Endpoint.list(filter=f'display_name="{ENDPOINT_NAME}"')
    if endpoints:
        return endpoints[0]
    if create:
        return aiplatform.Endpoint.create(display_name=ENDPOINT_NAME)
    raise SystemExit("No endpoint found. Run: python deploy.py deploy")


def load_features() -> list[str]:
    bucket = storage.Client(project=PROJECT_ID).bucket(BUCKET.replace("gs://", ""))
    return json.loads(bucket.blob(META_BLOB).download_as_text())["features"]


def to_row(claim: dict, features: list[str]) -> list[float]:
    """Encode a claim in training column order. One-hot columns look like
    'provider_type=hospital'; any feature not given is 0."""
    return [float(claim.get(f, 0)) for f in features]


def deploy() -> None:
    model = get_champion()
    endpoint = get_endpoint(create=True)
    if endpoint.list_models():
        print(
            "Endpoint already serves:", [m.display_name for m in endpoint.list_models()]
        )
        return
    print(f"Deploying {MODEL_NAME} v{model.version_id} to {ENDPOINT_NAME} ...")
    model.deploy(
        endpoint=endpoint,
        deployed_model_display_name=f"{MODEL_NAME}-v{model.version_id}",
        machine_type="n1-standard-2",
        min_replica_count=1,
        max_replica_count=2,
        traffic_percentage=100,
        service_account=SERVICE_ACCOUNT,
        sync=True,
    )
    print("Deployed. Endpoint ID:", endpoint.name)


SAMPLE_CLAIMS = {
    "high_risk": {
        "member_age": 41,
        "n_procedures": 9,
        "claim_amount": 18500.0,
        "days_since_policy_start": 3,
        "amount_per_procedure": 2055.6,
        "member_claims_prev_30d": 4,
        "provider_avg_amount": 6100.0,
        "amount_vs_type_avg": 5.2,
        "same_amount_repeats": 1,
        "is_weekend": 1,
        "provider_type=hospital": 1,
        "diagnosis_group=musculoskeletal": 1,
    },
    "normal": {
        "member_age": 34,
        "n_procedures": 1,
        "claim_amount": 420.0,
        "days_since_policy_start": 210,
        "amount_per_procedure": 420.0,
        "member_claims_prev_30d": 0,
        "provider_avg_amount": 460.0,
        "amount_vs_type_avg": 0.95,
        "same_amount_repeats": 0,
        "is_weekend": 0,
        "provider_type=clinic": 1,
        "diagnosis_group=respiratory": 1,
    },
}


def predict() -> None:
    endpoint = get_endpoint()
    features = load_features()
    rows = [to_row(claim, features) for claim in SAMPLE_CLAIMS.values()]
    predictions = endpoint.predict(instances=rows).predictions
    for name, p in zip(SAMPLE_CLAIMS, predictions):
        score = float(p[0] if isinstance(p, list) else p)
        print(f"{name:<10} fraud probability = {score:.3f}")


def undeploy() -> None:
    for endpoint in aiplatform.Endpoint.list(filter=f'display_name="{ENDPOINT_NAME}"'):
        endpoint.undeploy_all()
        endpoint.delete()
        print("Deleted endpoint", endpoint.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["deploy", "predict", "undeploy"])
    {"deploy": deploy, "predict": predict, "undeploy": undeploy}[
        parser.parse_args().action
    ]()
