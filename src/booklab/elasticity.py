import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

def fit_elasticity(df, control_marketing=True, by_genre=True):
    d = df.copy()
    d["ln_q"] = np.log(d["units"])              # outcome
    d["ln_p"] = np.log(d["price"])              # regressor of interest
    d["season"] = np.sin(2 * np.pi * d["week"] / 52)
    controls = " + marketing + season" if control_marketing else ""
    if by_genre:
        # separate elasticity per genre via interaction; C(title) = title fixed effects
        formula = f"ln_q ~ C(genre):ln_p + C(title){controls}"
    else:
        formula = f"ln_q ~ ln_p + C(title){controls}"
    model = smf.ols(formula, data=d)
    return model.fit(cov_type="cluster", cov_kwds={"groups": d["title"]})

def optimal_price(cost, elasticity):
    if elasticity >= -1:
        raise ValueError("No finite optimum when |elasticity| <= 1")
    return cost * elasticity / (1 + elasticity)