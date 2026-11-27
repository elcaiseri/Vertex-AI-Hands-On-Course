from google.cloud import aiplatform

from config import BUCKET, PROJECT_ID, REGION

aiplatform.init(project=PROJECT_ID, location=REGION, staging_bucket=BUCKET)

# Prebuilt XGBoost serving image; must match the xgboost version you trained with (2.1).
SERVE_IMAGE = "us-docker.pkg.dev/vertex-ai/prediction/xgboost-cpu.2-1:latest"

model = aiplatform.Model.upload(
    display_name="fraud-xgb",
    artifact_uri=f"{BUCKET}/runs/fraud-xgb-v1/model",
    serving_container_image_uri=SERVE_IMAGE,
    labels={"use_case": "fwa", "owner": "kassem"},
    version_aliases=["champion"],
    version_description="v1 baseline, 400 trees, depth 6",
)
print(model.resource_name, model.version_id)
