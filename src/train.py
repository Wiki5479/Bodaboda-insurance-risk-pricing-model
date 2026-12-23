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