import asyncio
import os

from agentplatform.frameworks.adk import AdkApp
from google.adk.agents import Agent

from config import GEMINI_MODEL

PROJECT = os.environ.get("CLAIMS_PROJECT", "claims-intel-ksa")
REGION = "us-central1"
ENDPOINT_ID = os.environ.get("FRAUD_ENDPOINT_ID", "<your-endpoint-id>")
RAG_CORPUS = os.environ.get("RAG_CORPUS", "<projects/.../ragCorpora/...>")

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


def _bq_row(sql: str, **params) -> dict:
    from google.cloud import bigquery

    bq = bigquery.Client(project=PROJECT)
    cfg = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter(k, "STRING", v) for k, v in params.items()
        ]
    )
    rows = list(bq.query(sql, job_config=cfg).result())
    return dict(rows[0]) if rows else {}


def get_claim(claim_id: str) -> dict:
    """Return the stored details of one insurance claim by its claim ID, e.g. C0001234."""
    r = _bq_row(
        f"SELECT * EXCEPT(is_fraud) FROM `{PROJECT}.claims.test` WHERE claim_id = @c",
        c=claim_id,
    )
    return {k: str(v) for k, v in r.items()} or {"error": "claim not found"}


def score_claim(claim_id: str) -> dict:
    """Return the fraud model's probability (0 to 1) that a claim is fraudulent."""
    from google.cloud import aiplatform

    r = _bq_row(
        f"SELECT * FROM `{PROJECT}.claims.test` WHERE claim_id = @c", c=claim_id
    )
    if not r:
        return {"error": "claim not found"}
    row = [float(r[f]) for f in NUM] + [float(r["is_weekend"])]
    row += [float(r[c] == v) for c, vals in CATS.items() for v in vals]
    ep = aiplatform.Endpoint(ENDPOINT_ID, project=PROJECT, location=REGION)
    return {
        "claim_id": claim_id,
        "fraud_probability": round(
            float(ep.predict(instances=[row]).predictions[0]), 3
        ),
    }


def get_provider_stats(provider_id: str) -> dict:
    """Return claim count, average claim amount and historical fraud rate for a provider ID, e.g. P0007."""
    r = _bq_row(
        f"""SELECT COUNT(*) n_claims, ROUND(AVG(claim_amount)) avg_amount, ROUND(AVG(is_fraud), 3) fraud_rate
                   FROM `{PROJECT}.claims.train` WHERE provider_id = @p""",
        p=provider_id,
    )
    return {k: str(v) for k, v in r.items()}


def check_policy(question: str) -> list[str]:
    """Search the insurance policy documents and return the most relevant passages for a coverage question."""
    import agentplatform
    from agentplatform import types
    from google.genai import types as gt

    client = agentplatform.Client(project=PROJECT, location="us-central1")
    res = client.rag.retrieve_contexts(
        vertex_rag_store=gt.VertexRagStore(
            rag_resources=[gt.VertexRagStoreRagResource(rag_corpus=RAG_CORPUS)]
        ),
        query=types.RagQuery(
            text=question, rag_retrieval_config=gt.RagRetrievalConfig(top_k=3)
        ),
    )
    return [c.text for c in res.contexts.contexts]


root_agent = Agent(
    model=GEMINI_MODEL,  # same ID as GEMINI_MODEL in config.py
    name="claims_investigator",
    instruction=(
        "You help health-insurance fraud investigators. For a claim: get its details, score it, "
        "check the provider's history, and check the policy when coverage matters. "
        "Recommend one action: approve, request documents, or refer to investigation. "
        "Cite the numbers you used. Never invent data. Reply in the user's language (Arabic or English)."
    ),
    tools=[get_claim, score_claim, get_provider_stats, check_policy],
)
app = AdkApp(agent=root_agent)


async def main():
    async for event in app.async_stream_query(
        user_id="inv-001", message="Investigate claim C0091234. Should we pay it?"
    ):
        print(event)


asyncio.run(main())
