from google.cloud import aiplatform

from config import BUCKET, PROJECT_ID, REGION

print("Initializing AI Platform with project:", PROJECT_ID, "and region:", REGION)
aiplatform.init(project=PROJECT_ID, location=REGION, staging_bucket=BUCKET)
print(aiplatform.Model.list())  # []
