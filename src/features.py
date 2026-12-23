#FEATURES.PY
  #modifying the dataset
import pandas as pd
pol = pd.read_csv("E:/Bodaboda-insurance-risk-pricing-model/data/raw/policies.csv")
pol.head(5)
pol.columns
pol = pol.rename(columns={
    "urban": "area_type",})
pol["area_type"] = pol["area_type"].map({
    1: "Urban",
    0: "Rural"
})
import os

# Specify folder location
save_path = r"E:\Bodaboda-insurance-risk-pricing-model\data\processed"

# Create folder if it doesn't exist
os.makedirs(save_path, exist_ok=True)

# Save dataset
pol.to_csv(os.path.join(save_path, "processed_policies.csv"), index=False)

print("Dataset saved successfully!")
    
pol.head()


   #feature engineering

CAT_COL = [
    "area_type",
    "cover_type",
    "licence_status",
    "ownership",
    "helmet_use",
    "sacco_member"
]

NUM_COL = [
    "rider_age",
    "riding_experience_years",
    "night_riding_share",
    "engine_cc",
    "bike_age_years",
    "sum_insured_kes",
    "hours_per_day",
    "passengers_per_day"
]
    #exploring different bands exposure risks  on  frequency-severity 
def add_features(pol):
    pol = pol.copy()
    pol["age_band"] = pd.cut(pol["rider_age"],bins = [17, 24, 34, 49, 100],
    labels=["18-24", "25-34", "35-49", "50+"]).astype(str)
    
    pol["exp_band"] = pd.cut(pol["riding_experience_years"],bins = [-1, 1, 4, 9, 100],
    labels=["0-1", "2-4", "5-9", "10+"])
    
    pol["night_band"] = pd.cut(pol["night_riding_share"],bins = [-0.01, 0.10, 0.25, 1.0],
    labels=["Low", "Mid", "High"])
    
    bike_age = pol["bike_age_years"]
    pol["bike_age_band"] = pd.cut(bike_age,bins = [-1, 3, 6, 50],
    labels=["0-3", "4-6", "7+"])

    return pol


