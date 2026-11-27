import os

PROJECT_ID = os.getenv("PROJECT_ID", "claims-intel-ksa")
REGION = "us-central1"
BUCKET = f"gs://{PROJECT_ID}-ml"
BQ_DATASET = "claims"
SERVICE_ACCOUNT = f"vertex-runner@{PROJECT_ID}.iam.gserviceaccount.com"
GEMINI_MODEL = "gemini-3.8-flash"  # check Model Garden for the current Flash ID
