"""
Turn the risk scores into a targeting decision, and stress-test the assumption
that targeting the highest-risk users is the right policy.

Uses the leakage-safe model (run B) on its held-out test set.
"""


import numpy as np, pandas as pd, xgboost as xgb, shap

from pipeline import load, split_random, CATS

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "online_shoppers_intention.csv"
ART = ROOT / "artifacts"


np.random.seed(0)
p = np.load(ART / "p_test_B.npy")
y = pd.read_csv(ART / "y_test_B.csv")["no_convert"].values
n = len(y)

VALUE_PER_SIGNUP = 40.0   # $ margin from one converted user
COST_PER_TOUCH   = 0.60   # $ cost of one intervention (push + discount amortised)

print(f"test users={n}  actual non-converters={y.sum()} ({y.mean():.1%})")
print(f"assumptions: ${VALUE_PER_SIGNUP:.0f}/signup, ${COST_PER_TOUCH:.2f}/touch\n")

order = np.argsort(-p)          # highest risk first
ranked_y = y[order]
ranked_p = p[order]

print("--- targeting capture curve (rank by P(no convert), descending) ---")
rows = []
for k in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00]:
    m = int(n * k)
    sel = ranked_y[:m]
    rows.append({
        "contact_top_%": f"{k:.0%}",
        "n_contacted": m,
        "precision(are non-conv)": sel.mean(),
        "recall(of all non-conv)": sel.sum() / y.sum(),
        "random_precision": y.mean(),
        "lift": sel.mean() / y.mean(),
    })
print(pd.DataFrame(rows).round(4).to_string(index=False))

# ---------------------------------------------------------------
# The critical question: are high-risk users PERSUADABLE?
# Propensity ranking assumes they are. Two uplift shapes say otherwise.
# ---------------------------------------------------------------
def sim(policy_mask, uplift_vec):
    """Expected incremental signups and profit for a targeting policy."""
    # only users who would NOT have converted can be recovered
    recoverable = (y == 1) & policy_mask
    inc = (uplift_vec * recoverable).sum()
    cost = policy_mask.sum() * COST_PER_TOUCH
    return inc, inc * VALUE_PER_SIGNUP - cost, cost

# scenario 1: flat uplift - intervention works equally on everyone
u_flat = np.full(n, 0.06)
# scenario 2: persuadability - effect peaks for users on the fence, ~0 for the doomed
u_pers = 0.30 * (p * (1 - p)) / 0.25   # scaled p(1-p), max 0.30 at p=0.5

policies = {}
for k in [0.10, 0.20, 0.30, 0.50]:
    m = np.zeros(n, bool); m[order[:int(n * k)]] = True
    policies[f"top {k:.0%} by risk"] = m
# target the fence-sitters instead
band = (p >= 0.45) & (p <= 0.85)
policies[f"risk band 0.45-0.85 ({band.mean():.0%} of base)"] = band
rnd = np.zeros(n, bool); rnd[np.random.choice(n, int(n * 0.30), replace=False)] = True
policies["random 30% (control)"] = rnd
policies["blanket 100%"] = np.ones(n, bool)

for name, uv in [("SCENARIO 1: flat uplift (+6pp for everyone)", u_flat),
                 ("SCENARIO 2: persuadables only (peak at p=0.5)", u_pers)]:
    print(f"\n--- {name} ---")
    out = []
    for pname, mask in policies.items():
        inc, profit, cost = sim(mask, uv)
        out.append({"policy": pname, "n_touched": int(mask.sum()),
                    "incr_signups": round(inc, 1), "cost$": round(cost, 0),
                    "net_profit$": round(profit, 0),
                    "$/incr_signup": round(cost / inc, 2) if inc > 0 else np.nan})
    print(pd.DataFrame(out).to_string(index=False))

# ---------------------------------------------------------------
print("\n\n--- SHAP: what actually drives predicted non-conversion ---")
X, yy, _ = load(drop_pagevalues=True)
X_tr, y_tr, X_va, y_va, X_te, y_te = split_random(X, yy)
model = xgb.XGBClassifier()
model.load_model(ART / "model_B.json")

# exact tree SHAP via the booster, which understands the categorical dtypes
dm = xgb.DMatrix(X_te, enable_categorical=True)
contrib = model.get_booster().predict(dm, pred_contribs=True)
sv, bias = contrib[:, :-1], contrib[:, -1]
print(f"(base log-odds = {bias[0]:.3f})")

imp = pd.Series(np.abs(sv).mean(0), index=X_te.columns).sort_values(ascending=False)
print("\nmean |SHAP| (log-odds of NOT converting):")
print(imp.head(12).round(4).to_string())

print("\ndirection check - mean SHAP by feature tercile (positive = pushes toward NOT converting):")
for f in ["ExitRates", "BounceRates", "ProductRelated", "ProductRelated_Duration", "Administrative"]:
    col = X_te[f].astype(float)
    t = pd.qcut(col.rank(method="first"), 3, labels=["low", "mid", "high"])
    s = pd.Series(sv[:, X_te.columns.get_loc(f)]).groupby(t.values, observed=True).mean()
    print(f"  {f:26s} low={s['low']:+.3f}  mid={s['mid']:+.3f}  high={s['high']:+.3f}")

print("\ncategorical effects (mean SHAP by level, positive = less likely to convert):")
for f in ["VisitorType", "Month"]:
    s = pd.Series(sv[:, X_te.columns.get_loc(f)]).groupby(X_te[f].values, observed=True).agg(["mean", "size"])
    print(f"  -- {f}")
    print(s.sort_values("mean", ascending=False).round(3).to_string())
