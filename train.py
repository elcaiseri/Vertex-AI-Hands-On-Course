import argparse
import json
import os

import xgboost as xgb
from google.cloud import bigquery
from sklearn.metrics import average_precision_score, roc_auc_score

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
    for col, vals in CATS.items():
        for v in vals:
            X[f"{col}={v}"] = (df[col] == v).astype(int)
    return X


p = argparse.ArgumentParser()
p.add_argument("--project")
p.add_argument("--dataset", default="claims")
p.add_argument("--max_depth", type=int, default=6)
p.add_argument("--n_estimators", type=int, default=400)
p.add_argument("--learning_rate", type=float, default=0.05)
a = p.parse_args()

bq = bigquery.Client(project=a.project)
load = lambda t: bq.query(f"SELECT * FROM `{a.project}.{a.dataset}.{t}`").to_dataframe()
train, test = load("train"), load("test")
Xtr, ytr, Xte, yte = encode(train), train.is_fraud, encode(test), test.is_fraud

model = xgb.XGBClassifier(
    n_estimators=a.n_estimators,
    max_depth=a.max_depth,
    learning_rate=a.learning_rate,
    scale_pos_weight=(ytr == 0).sum() / (ytr == 1).sum(),
    tree_method="hist",
    eval_metric="aucpr",
)
model.fit(Xtr.values, ytr.values)

proba = model.predict_proba(Xte.values)[:, 1]
k = max(1, int(len(proba) * 0.01))  # investigators review the top 1%
top = proba.argsort()[::-1][:k]
metrics = {
    "pr_auc": float(average_precision_score(yte, proba)),
    "roc_auc": float(roc_auc_score(yte, proba)),
    "precision_at_top1pct": float(yte.values[top].mean()),
    "recall_at_top1pct": float(yte.values[top].sum() / yte.sum()),
}
print(json.dumps(metrics))

out = os.environ.get("AIP_MODEL_DIR", "model_out").replace("gs://", "/gcs/")
os.makedirs(out, exist_ok=True)
model.get_booster().save_model(
    f"{out}/model.bst"
)  # file name the serving container expects
json.dump(
    {"features": list(Xtr.columns), "metrics": metrics},
    open(f"{out}/../meta.json", "w"),
)
