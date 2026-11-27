import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N, N_MEMBERS, N_PROVIDERS = 100_000, 15_000, 400

providers = pd.DataFrame(
    {
        "provider_id": [f"P{i:04d}" for i in range(N_PROVIDERS)],
        "provider_type": rng.choice(
            ["hospital", "clinic", "pharmacy", "lab"],
            N_PROVIDERS,
            p=[0.2, 0.45, 0.25, 0.1],
        ),
        "city": rng.choice(
            ["Riyadh", "Jeddah", "Dammam", "Makkah", "Madinah"], N_PROVIDERS
        ),
    }
)
bad_providers = set(
    rng.choice(providers.provider_id, 20, replace=False)
)  # 5% inflate prices

members = pd.DataFrame(
    {
        "member_id": [f"M{i:06d}" for i in range(N_MEMBERS)],
        "member_age": rng.integers(0, 80, N_MEMBERS),
        "policy_start": pd.to_datetime("2025-01-01")
        + pd.to_timedelta(rng.integers(0, 540, N_MEMBERS), "D"),
    }
)

df = pd.DataFrame(
    {
        "claim_id": [f"C{i:07d}" for i in range(N)],
        "member_id": rng.choice(members.member_id, N),
        "provider_id": rng.choice(providers.provider_id, N),
        "service_date": pd.to_datetime("2025-03-01")
        + pd.to_timedelta(rng.integers(0, 600, N), "D"),
        "diagnosis_group": rng.choice(
            [
                "respiratory",
                "cardio",
                "diabetes",
                "musculoskeletal",
                "maternity",
                "dental",
                "other",
            ],
            N,
        ),
        "n_procedures": rng.poisson(1.6, N) + 1,
    }
)
df = df.merge(members, on="member_id").merge(providers, on="provider_id")
df = df[df.service_date >= df.policy_start].reset_index(drop=True)
base = {"hospital": 2500, "clinic": 450, "pharmacy": 180, "lab": 300}
df["claim_amount"] = (
    df.provider_type.map(base) * df.n_procedures * rng.lognormal(0, 0.35, len(df))
).round(2)
df["is_fraud"] = 0

# Pattern 1: inflated pricing at bad providers (60% of their claims)
m = df.provider_id.isin(bad_providers) & (rng.random(len(df)) < 0.6)
df.loc[m, "claim_amount"] *= rng.uniform(1.8, 3.5, m.sum())
df.loc[m, "is_fraud"] = 1
# Pattern 2: procedure stuffing
m = rng.random(len(df)) < 0.01
df.loc[m, "n_procedures"] += rng.integers(5, 12, m.sum())
df.loc[m, "is_fraud"] = 1
# Pattern 3: early claims within 7 days of policy start with high amounts
early = (df.service_date - df.policy_start).dt.days < 7
m = early & (rng.random(len(df)) < 0.3)
df.loc[m, "claim_amount"] *= 4
df.loc[m, "is_fraud"] = 1
# Pattern 4: duplicates (same member, provider, amount, next day)
dup = df.sample(frac=0.01, random_state=1).copy()
dup["claim_id"] = "D" + dup.claim_id.str[1:]
dup["service_date"] += pd.Timedelta(days=1)
dup["is_fraud"] = 1
df = pd.concat([df, dup], ignore_index=True)

df["claim_amount"] = df.claim_amount.round(2)
df.to_csv("claims.csv", index=False)
print(len(df), "claims,", round(df.is_fraud.mean() * 100, 2), "% fraud")
