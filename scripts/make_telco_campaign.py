"""SEMI-SYNTHETIC retention campaign on the Telco data.

Real: the customers, their features, and the churn outcome WITHOUT an offer.
SIMULATED: who got the offer (random, 50%) and the effect of the offer.

The effect that this script writes into the data:
- persuadable : month-to-month contract, tenure 6 to 48 months. The offer prevents a
                real churn with probability 0.50.
- weak        : other month-to-month customers. Probability 0.15.
- sleeping dog: longer contract + electronic check. The offer CAUSES a churn with
                probability 0.06 (the contact reminds the customer to leave).
- no effect   : all other customers.

Results on this file show if the pipeline can find a known effect in data of this size.
They say nothing about the effect of a real offer on real customers.

    python scripts/make_telco_campaign.py --output data/telco_campaign.csv
"""

import argparse

import numpy as np
import pandas as pd


def make(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(df)
    churn = (df["Churn"] == "Yes").to_numpy()
    m2m = (df["Contract"] == "Month-to-month").to_numpy()
    tenure = df["tenure"].to_numpy()
    persuadable = m2m & (tenure >= 6) & (tenure <= 48)
    weak = m2m & ~persuadable
    sleeping = ~m2m & (df["PaymentMethod"] == "Electronic check").to_numpy()
    prevent = np.select([persuadable, weak], [0.50, 0.15], 0.0)
    cause = np.where(sleeping, 0.06, 0.0)
    treated = rng.integers(0, 2, n)
    u = rng.random(n)
    churn_if_treated = np.where(churn, u >= prevent, u < cause)
    out = df.drop(columns=["Churn"]).copy()
    out["treated"] = treated
    out["churned"] = np.where(treated == 1, churn_if_treated, churn).astype(int)
    # Expected benefit of the offer for this customer, given the real outcome with no offer
    out["true_effect"] = np.where(churn, prevent, -cause)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw/telco_churn.csv")
    ap.add_argument("--output", default="data/telco_campaign.csv")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    frame = make(pd.read_csv(a.input), a.seed)
    frame.to_csv(a.output, index=False)
    print(f"Wrote {len(frame)} rows (simulated treatment) to {a.output}")
