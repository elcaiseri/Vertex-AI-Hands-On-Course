# cleanup_feature_store.py: delete the online store and its feature views (stops node-hour billing)
import vertexai
from vertexai.resources.preview import feature_store

from config import PROJECT_ID, REGION

vertexai.init(project=PROJECT_ID, location=REGION)

store = feature_store.FeatureOnlineStore("claims_online")
store.delete(force=True)  # force=True also deletes provider_view and member_view
print("Deleted online store claims_online")

# The BigQuery tables (claims.provider_features, claims.member_features) stay;
# they cost only storage and the capstone reuses them.
