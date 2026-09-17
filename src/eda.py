

import pandas as pd, numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "online_shoppers_intention.csv"
ART = ROOT / "artifacts"


pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

df = pd.read_csv(DATA)
print("shape:", df.shape)
print("\ndtypes:\n", df.dtypes)
print("\nnulls:", df.isna().sum().sum())
print("\nduplicate rows:", df.duplicated().sum())

# target: predict NON-conversion (matches "users who may not sign up")
df["no_convert"] = (~df["Revenue"]).astype(int)
print("\ntarget balance (no_convert=1 means did NOT convert):")
print(df["no_convert"].value_counts(normalize=True).rename("share"))

print("\n--- numeric summary ---")
num = df.select_dtypes(include=[np.number]).drop(columns=["no_convert"])
print(num.describe().T[["mean","std","min","50%","max"]])

print("\n--- categorical cardinality ---")
for c in ["Month","VisitorType","Weekend","OperatingSystems","Browser","Region","TrafficType"]:
    print(f"{c:20s} n_unique={df[c].nunique():3d}")

print("\n--- conversion rate by month (temporal ordering check) ---")
morder = ["Feb","Mar","May","June","Jul","Aug","Sep","Oct","Nov","Dec"]
g = df.groupby("Month").agg(n=("no_convert","size"), convert_rate=("Revenue","mean"))
print(g.reindex(morder))

print("\n--- conversion rate by VisitorType ---")
print(df.groupby("VisitorType").agg(n=("no_convert","size"), convert_rate=("Revenue","mean")))

print("\n--- PageValues: leakage smell check ---")
print("PageValues == 0 share:", (df.PageValues==0).mean().round(4))
print("convert rate | PageValues==0 :", df.loc[df.PageValues==0,"Revenue"].mean().round(4))
print("convert rate | PageValues >0 :", df.loc[df.PageValues>0,"Revenue"].mean().round(4))
