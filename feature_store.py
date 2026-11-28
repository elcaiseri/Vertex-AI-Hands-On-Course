import vertexai
from vertexai.resources.preview import feature_store

from config import PROJECT_ID, REGION

vertexai.init(project=PROJECT_ID, location=REGION)

store = feature_store.FeatureOnlineStore.create_bigtable_store(
    "claims_online"
)  # Optimized serving can no longer be created
prov_view = store.create_feature_view(
    name="provider_view",
    source=feature_store.utils.FeatureViewBigQuerySource(
        uri=f"bq://{PROJECT_ID}.claims.provider_features",
        entity_id_columns=["provider_id"],
    ),
    sync_config="0 */6 * * *",
)
prov_view.sync()  # first sync now; the cron keeps it fresh

# Read from the feature view to verify the data is available online
view = feature_store.FeatureView(
    name="provider_view", feature_online_store_id="claims_online"
)
print(view.read(key=["P0007"]).to_dict())


# TODO: Practice: write a score_claim(claim) function that takes only the raw claim fields, fetches provider and member features from the online store, builds the feature row, and calls your endpoint. That is a real-time scoring service in about 30 lines.
