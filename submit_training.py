from google.cloud import aiplatform

from config import BUCKET, PROJECT_ID, REGION, SERVICE_ACCOUNT

aiplatform.init(project=PROJECT_ID, location=REGION, staging_bucket=BUCKET)

# Any prebuilt Python 3.10 training image works, because the job pip-installs `requirements`.
# Swap in the newest scikit-learn or XGBoost CPU image from the prebuilt containers page if you like.
TRAIN_IMAGE = "us-docker.pkg.dev/vertex-ai/training/tf-cpu.2-17.py310:latest"

job = aiplatform.CustomTrainingJob(
    display_name="fraud-xgb",
    script_path="train.py",
    container_uri=TRAIN_IMAGE,
    requirements=[
        "xgboost==2.1.4",
        "google-cloud-bigquery",
        "db-dtypes",
        "pandas",
        "scikit-learn",
    ],
)
job.run(
    args=[f"--project={PROJECT_ID}"],
    machine_type="n1-standard-4",
    replica_count=1,
    base_output_dir=f"{BUCKET}/runs/fraud-xgb-v1",  # model lands in .../model/
    service_account=SERVICE_ACCOUNT,
)
