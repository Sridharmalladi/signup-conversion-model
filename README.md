# Predicting who won't convert

A funnel drop-off model. Someone lands at the top of the funnel, and we want to know early whether they'll finish it, so marketing can intervene on the ones who look like they're about to walk.

I'd built a version of this before on install → signup data at work, where flagging likely non-signups and targeting them lifted conversion over a control group. This repo rebuilds the same idea on a public dataset so the whole thing is reproducible, and then actually pressure-tests it. The interesting part isn't the model. It's what the evaluation says about whether the targeting strategy was ever the right one.

## The data

[UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) — 12,330 browsing sessions, 17 features, and a flag for whether the session ended in a purchase.

It maps onto the install→signup problem almost directly:

| Install → signup | This dataset |
| --- | --- |
| User installs the app | User starts a session |
| Do they sign up? | Does the session end in a purchase? |
| ~85% never sign up | 84.4% never purchase |
| Behavioural signals from the first session | Page counts, durations, bounce/exit rates |

I flipped the target so `no_convert = 1` means the user did *not* convert. That way the class you actually care about is the positive class and precision/recall read the way a campaign team talks.

## Headline

Three iterations, each one stripping away something that was making the earlier number look better than it was.

| # | Setup | ROC-AUC | PR-AUC (converters) | Brier |
| --- | --- | --- | --- | --- |
| 1 | Everything in, random split | **0.931** | 0.744 | 0.107 |
| 2 | Dropped the leaky feature | **0.775** | 0.369 | 0.185 |
| 3 | Time-based split | **0.676** | 0.325 | 0.231 |

0.931 → 0.676. Iteration 3 is the honest number.

### What happened between 1 and 2

`PageValues` was carrying 72% of the model's total gain. Sessions where it's zero convert at 3.9%; sessions where it's above zero convert at 56%.

It's a Google Analytics field derived from transaction revenue on the pages a user saw. So it's partly downstream of the thing being predicted. Keeping it gives you a model that scores beautifully offline and can't be trusted in production, because at decision time you don't have it yet.

Dropping it cost 0.16 AUC. That's the price of the number being real.

Worth checking for the equivalent in any funnel model — anything computed after the conversion event, or from a table that only gets populated once conversion happens.

### What happened between 2 and 3

Random train/test splits leak time. A session from November ends up in training while its near-twin ends up in test, and the model gets credit for pattern-matching a seasonal effect it will never see coming in deployment.

Retraining on Feb–Sep and testing on Nov–Dec cost another 0.10 AUC. Conversion rates in this data climb from 1.6% in February to 25.4% in November, so the shift is real and large.

### Is the gradient boosting earning its keep?

Not really.

| | Logistic regression | XGBoost |
| --- | --- | --- |
| Iteration 2 (AUC) | 0.742 | 0.775 |
| Iteration 3 (AUC) | 0.675 | 0.676 |
| Iteration 3 (Brier) | 0.444 | 0.231 |

On the realistic split the two are tied on ranking. XGBoost is worth keeping only because it stays calibrated where logistic regression falls apart, and calibration is what you need if you're going to set a spend threshold on the score. If you just need a ranking, the simpler model is fine.

## The thing I didn't expect

The model ranks well. It's just that ranking by "won't convert" turns out to be worth very little.

| Contact the top… | How many are genuine non-converters | Lift over contacting at random |
| --- | --- | --- |
| 5% | 100.0% | 1.19× |
| 20% | 99.2% | 1.18× |
| 50% | 95.6% | 1.13× |

Best case is 1.19×. Not because the model is weak — because 84% of everyone already fails to convert. There's barely any headroom above the base rate. Predicting "this person won't convert" is close to free. The hard and valuable prediction is the other direction: finding the 15% who will.

And it gets worse when you look at who's actually in the top bucket. The highest-risk decile converts at **0.4%**. Those users aren't on the fence. They're gone. Spending budget on them buys nothing.

## So who should you actually target?

I simulated it at $40 per signup and $0.60 per touch, under two assumptions about how an intervention works.

**A. The intervention helps everyone equally (+6pp across the board)**

| Policy | Cost per extra signup |
| --- | --- |
| Top 10% by risk | $10.04 |
| Top 30% by risk | $10.14 |
| Mid-risk band (0.45–0.85) | $11.51 |
| Random 30% | $11.46 |

**B. The intervention only moves people who were undecided**

| Policy | Cost per extra signup |
| --- | --- |
| Top 10% by risk | $18.47 |
| Top 30% by risk | $6.45 |
| Mid-risk band (0.45–0.85) | **$2.70** |
| Random 30% | $3.27 |

Same model, same scores, opposite conclusion. Under B, going after the highest-risk users is the *worst* option available and you'd do better picking people at random.

This is the gap between propensity and uplift. A propensity model tells you who won't convert. It says nothing about who you can change. Those are different people, and on this data they're almost disjoint.

Which assumption holds is an empirical question — you can only answer it with a randomised holdout, which is also the only way to know that your campaign worked at all. So if you ran a proper control, your measured lift is real. But if the users you picked were chosen by "highest probability of not converting", you likely captured a fraction of what was available.

Next step for this repo is a two-model uplift estimator to rank by treatment effect instead, and compare the two rankings head to head.

## What actually predicts drop-off

From SHAP values on the leakage-safe model:

- **Exit rate** dominates everything else. High exit rate pushes strongly toward not converting.
- **Time on product pages** is the next strongest. Low engagement early is the tell.
- **Returning visitors convert slightly worse than new ones**, which is counterintuitive until you remember that returning without buying is itself evidence of browsing behaviour rather than buying intent.
- **Seasonality is big.** November helps a lot, December and March hurt.

Nothing exotic. Engagement depth and exit behaviour in the first session carry most of the signal, which is consistent with what onboarding funnels look like generally.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/eda.py        # data profile and the leakage check
python src/pipeline.py   # trains all three iterations, writes artifacts/metrics.json
python src/business.py   # targeting simulation and SHAP
```

On macOS XGBoost needs OpenMP: `brew install libomp`.

## Caveats

- 12k rows is small. The iteration-3 test set is two months of traffic, so those numbers carry real variance.
- The dollar figures in the simulation are illustrative. The point is the ranking of policies flipping between assumptions, not the absolute numbers.
- The uplift curves in scenario B are assumed, not measured. Nothing in an observational dataset can tell you the true treatment effect. That needs an experiment.
