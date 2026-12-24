          # src/train.py ---------i

import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor, GammaRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from features import add_features, CAT_COL

pol = add_features(pd.read_csv("E:/Bodaboda-insurance-risk-pricing-model/data/processed/processed_policies.csv"))
clm = pd.read_csv("E:/Bodaboda-insurance-risk-pricing-model/data/raw/claims.csv")

   #splitting the datasets into training data and testing data
train_x, test_x = next(GroupShuffleSplit(test_size=0.25, random_state=42).split(pol, groups=pol["policy_id"]))
train, test = pol.iloc[train_x], pol.iloc[test_x]

def make_pipe(model):
    prep = ColumnTransformer([("cat", OneHotEncoder(drop="first"), CAT_COL)])
    return Pipeline([("prep", prep), ("glm", model)])
    
      #poisson regression model for claims frequency
    
freq = make_pipe(PoissonRegressor(alpha=1e-4, max_iter=1000))
freq.fit(train[CAT_COL], train["valid_claim_count"] / train["exposure_years"],
glm__sample_weight=train["exposure_years"])


 #train.py ............ ii
# gamma regression for claim severity ie cost of claim

paid = clm[clm["status"] == "closed"].merge(pol, on="policy_id")
paid_train = paid[paid["policy_id"].isin(train["policy_id"])]
paid_test = paid[paid["policy_id"].isin(test["policy_id"])]
sev = make_pipe(GammaRegressor(alpha=1e-4, max_iter=1000))
sev.fit(paid_train[CAT_COL], paid_train["claim_amount_kes"])

  #saving the models
import joblib
import os
os.makedirs("models", exist_ok=True)
joblib.dump(freq, "models/freq_model.joblib")
joblib.dump(sev, "models/sev_model.joblib")

print(os.listdir("models"))


   #src/train.py -------------iii
  #reading the result

names = freq.named_steps["prep"].get_feature_names_out()
rel = pd.Series(np.exp(freq.named_steps["glm"].coef_), index=names).sort_values()
print(rel.round(2).to_string())







from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.base import clone


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

POLICY_PATH = ROOT / "data" / "processed" / "processed_policies.csv"
CLAIM_PATH = ROOT / "data" / "raw" / "claims.csv"

MODEL_DIR = ROOT / "models"
PROCESSED_DIR = ROOT / "data" / "processed"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

CAP = 100_000
TEST_SIZE = 0.25
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

pol = pd.read_csv(POLICY_PATH)
clm = pd.read_csv(CLAIM_PATH)

print("Policies loaded:", pol.shape)
print("Claims loaded:", clm.shape)


# --------------------------------------------------
# 3. DEFINE PREDICTOR VARIABLES
# --------------------------------------------------

CAT_COL = [
    "area_type",
    "cover_type",
    "licence_status",
    "ownership",
    "helmet_use",
    "sacco_member"
]

required_policy_cols = [
    "policy_id",
    "exposure_years"
] + CAT_COL

missing = [
    col for col in required_policy_cols
    if col not in pol.columns
]

if missing:
    raise ValueError(f"Missing policy columns: {missing}")


# --------------------------------------------------
# 4. CLEAN CLAIMS
# --------------------------------------------------

clm["status"] = (
    clm["status"].astype(str).str.strip().str.lower()
)

closed_claims = clm[
    clm["status"] == "closed"
].copy()

# Each claim should appear only once.
if closed_claims["claim_id"].duplicated().any():
    raise ValueError(
        "Duplicate claim_id values found. "
        "Check whether claims.csv contains multiple "
        "payment records for the same claim."
    )

closed_claims = closed_claims.dropna(
    subset=["policy_id", "claim_amount_kes"]
)

closed_claims = closed_claims[
    closed_claims["claim_amount_kes"] > 0
].copy()

print("Closed claims:", len(closed_claims))


# --------------------------------------------------
# 5. CREATE CLAIM COUNTS
# --------------------------------------------------

claim_counts = (
    closed_claims.groupby("policy_id")
    .size()
    .rename("valid_claim_count")
)

pol = pol.drop(
    columns=["valid_claim_count"],
    errors="ignore"
)

pol = pol.merge(
    claim_counts,
    on="policy_id",
    how="left",
    validate="one_to_one"
)

pol["valid_claim_count"] = (
    pol["valid_claim_count"].fillna(0)
)

pol["valid_claim_count"] = (
    pol["valid_claim_count"].astype(int)
)


# --------------------------------------------------
# 6. REMOVE INVALID POLICY RECORDS
# --------------------------------------------------

pol = pol[
    pol["exposure_years"] > 0
].copy()

if pol["policy_id"].duplicated().any():
    raise ValueError(
        "Policy dataset contains duplicate policy_id values."
    )


# --------------------------------------------------
# 7. SPLIT POLICIES INTO TRAIN AND TEST
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(
        pol,
        groups=pol["policy_id"]
    )
)

train = pol.iloc[train_idx].copy()
test = pol.iloc[test_idx].copy()

train_ids = set(train["policy_id"])
test_ids = set(test["policy_id"])

print("Training policies:", len(train))
print("Testing policies:", len(test))

print(
    "Training exposure:",
    train["exposure_years"].sum()
)

print(
    "Testing exposure:",
    test["exposure_years"].sum()
)


# --------------------------------------------------
# 8. ASSIGN CLAIMS TO TRAINING AND TEST GROUPS
# --------------------------------------------------

train_claims = closed_claims[
    closed_claims["policy_id"].isin(train_ids)
].copy()

test_claims = closed_claims[
    closed_claims["policy_id"].isin(test_ids)
].copy()

# Attach policy characteristics to individual claims.
train_claims = train_claims.merge(
    train[["policy_id"] + CAT_COL],
    on="policy_id",
    how="inner",
    validate="many_to_one"
)

test_claims = test_claims.merge(
    test[["policy_id"] + CAT_COL],
    on="policy_id",
    how="inner",
    validate="many_to_one"
)

print("Training claims:", len(train_claims))
print("Testing claims:", len(test_claims))


# --------------------------------------------------
# 9. CREATE PREPROCESSING PIPELINE
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        drop="first",
                        handle_unknown="ignore"
                    )
                )
            ]),
            CAT_COL
        )
    ]
)


# --------------------------------------------------
# 10. FIT FREQUENCY MODEL
# --------------------------------------------------

frequency_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    (
        "model",
        PoissonRegressor(
            alpha=1.0,
            max_iter=1000
        )
    )
])

# Frequency is claims per policy-year.
y_frequency = (
    train["valid_claim_count"]
    / train["exposure_years"]
)

frequency_model.fit(
    train[CAT_COL],
    y_frequency,
    model__sample_weight=train["exposure_years"]
)

print("Frequency model fitted.")


# --------------------------------------------------
# 11. FIT CAPPED SEVERITY MODEL
# --------------------------------------------------

train_claims["capped_amount"] = (
    train_claims["claim_amount_kes"]
    .clip(upper=CAP)
)

capped_severity_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    (
        "model",
        GammaRegressor(
            alpha=1.0,
            max_iter=1000
        )
    )
])

capped_severity_model.fit(
    train_claims[CAT_COL],
    train_claims["capped_amount"]
)

print("Capped severity model fitted.")


# --------------------------------------------------
# 12. FIT UNCAPPED SEVERITY MODEL
# --------------------------------------------------

uncapped_severity_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    (
        "model",
        GammaRegressor(
            alpha=1.0,
            max_iter=1000
        )
    )
])

uncapped_severity_model.fit(
    train_claims[CAT_COL],
    train_claims["claim_amount_kes"]
)

print("Uncapped severity model fitted.")


# --------------------------------------------------
# 13. CALCULATE TRAINING LARGE-LOSS ALLOWANCE
# --------------------------------------------------

train_claims["large_loss_excess"] = (
    train_claims["claim_amount_kes"] - CAP
).clip(lower=0)

training_large_loss = (
    train_claims["large_loss_excess"].sum()
)

training_exposure = train["exposure_years"].sum()

large_loss_per_year = (
    training_large_loss / training_exposure
)

print("Training large-loss excess:", training_large_loss)
print("Large-loss allowance per year:", large_loss_per_year)


# --------------------------------------------------
# 14. SAVE TRAINED MODELS
# --------------------------------------------------

joblib.dump(
    frequency_model,
    MODEL_DIR / "frequency_model.joblib"
)

joblib.dump(
    capped_severity_model,
    MODEL_DIR / "capped_severity_100k.joblib"
)

joblib.dump(
    uncapped_severity_model,
    MODEL_DIR / "uncapped_severity.joblib"
)

joblib.dump(
    {
        "cap": CAP,
        "large_loss_per_year": large_loss_per_year,
        "categorical_columns": CAT_COL
    },
    MODEL_DIR / "model_settings.joblib"
)

print("All models saved successfully.")


# --------------------------------------------------
# 15. SAVE THE SAME TRAIN/TEST SPLIT
# --------------------------------------------------

train.to_csv(
    PROCESSED_DIR / "train.csv",
    index=False
)

test.to_csv(
    PROCESSED_DIR / "test.csv",
    index=False
)

print("Training and testing datasets saved.")
