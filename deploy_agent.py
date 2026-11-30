import agentplatform

from claims_agent import app
from config import BUCKET, PROJECT_ID, REGION, SERVICE_ACCOUNT

client = agentplatform.Client(project=PROJECT_ID, location=REGION)
remote = client.runtimes.create(
    agent=app,
    config={
        "display_name": "claims-investigator",
        "staging_bucket": BUCKET,
        "requirements": [
            "google-cloud-agentplatform[adk,agent_engines]",
            "google-cloud-aiplatform",
            "google-cloud-bigquery",
            "db-dtypes",
        ],
        "extra_packages": ["claims_agent.py"],
        "env_vars": {
            "CLAIMS_PROJECT": PROJECT_ID,
            "FRAUD_ENDPOINT_ID": "<id>",
            "RAG_CORPUS": "<corpus name>",
        },
        "service_account": SERVICE_ACCOUNT,
    },
)
print(remote.api_resource.name)  # keep this resource name
