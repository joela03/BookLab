import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize
from booklab.simulate import GENRE_ELASTICITY

def did(df, treated_titles, t0, outcome="ln_q"):
    d = df.copy()
    d["ln_q"] = np.log(d["units"]); d["ln_p"] = np.log(d["price"])
    d["treated"] = d["title"].isin(treated_titles).astype(int)
    d["post"] = (d["week"] >= t0).astype(int)
    d["tp"] = d["treated"] * d["post"]
    res = smf.ols(f"{outcome} ~ tp + C(title) + C(week)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d["title"]})
    return res.params["tp"], res.conf_int().loc["tp"].values

def did_elasticity(df, treated_titles, t0):
    tq, _ = did(df, treated_titles, t0, "ln_q")
    tp, _ = did(df, treated_titles, t0, "ln_p")
    return tq / tp

def event_study(df, treated_titles, t0, window=12):
    d = df.copy()
    d["ln_q"] = np.log(d["units"])
    d["treated"] = d["title"].isin(treated_titles).astype(int)
    # NOTE: weeks further than `window` from t0 are pooled into the end bins (-window and +window)
    d["rel"] = (d["week"] - t0).clip(-window, window)
    terms = []
    for k in range(-window, window + 1):
        if k == -1:
            continue                                  # reference week
        d[f"k{k + window}"] = ((d["rel"] == k) & (d["treated"] == 1)).astype(int)
        terms.append(f"k{k + window}")
    f = "ln_q ~ " + " + ".join(terms) + " + C(title) + C(week)"
    return smf.ols(f, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["title"]})

def synthetic_weights(y_treated_pre, Y_donors_pre):
    # y_treated_pre: (T_pre,), Y_donors_pre: (T_pre, J)
    J = Y_donors_pre.shape[1]
    loss = lambda w: np.sum((y_treated_pre - Y_donors_pre @ w) ** 2)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    res = minimize(loss, np.full(J, 1 / J), bounds=[(0, 1)] * J,
                   constraints=cons, method="SLSQP")
    return res.x

def synthetic_gap(y_treated, Y_donors, t0):
    w = synthetic_weights(y_treated[:t0], Y_donors[:t0])
    return y_treated - Y_donors @ w  

def apply_price_cut(df, treated_titles, t0, cut=0.15):
    """Cut price for treated titles from week t0 and move units by the true elasticity."""
    d = df.copy()
    mask = d["title"].isin(treated_titles) & (d["week"] >= t0)
    eps = d.loc[mask, "genre"].map(GENRE_ELASTICITY)           # true elasticity per row
    d.loc[mask, "price"] = d.loc[mask, "price"] * (1 - cut)
    d.loc[mask, "units"] = (d.loc[mask, "units"] * (1 - cut) ** eps).round().clip(lower=1)
    return d

def eligible_titles(df, t0, window=12):
    """Titles on sale at least `window` weeks before t0, so each has a pre-period."""
    first_week = df.groupby("title")["week"].min()
    return first_week[first_week <= t0 - window].index