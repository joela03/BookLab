import numpy as np
from booklab.simulate import simulate_sales, GENRE_ELASTICITY
from booklab.elasticity import fit_elasticity
from booklab.metrics import recall_at_k, ndcg_at_k
from booklab.causal import apply_price_cut, eligible_titles, did_elasticity


def test_simulation_is_reproducible():
    a, b = simulate_sales(seed=1), simulate_sales(seed=1)
    assert a.equals(b)

def test_estimator_recovers_true_elasticity():
    df = simulate_sales(n_titles=400, seed=3)
    res = fit_elasticity(df, control_marketing=True, by_genre=True)
    for genre, true in GENRE_ELASTICITY.items():
        est = res.params[f"C(genre)[{genre}]:ln_p"]
        assert abs(est - true) < 0.15            # tolerance, not exact equality

def test_omitting_marketing_biases_estimate():
    df = simulate_sales(seed=3)
    naive = fit_elasticity(df, control_marketing=False, by_genre=False).params["ln_p"]
    full = fit_elasticity(df, control_marketing=True, by_genre=False).params["ln_p"]
    assert naive < full                          # negative bias, as the OVB formula predicts

def test_metrics_hand_example():
    assert recall_at_k([1, 2, 3], [3, 9], k=3) == 0.5
    assert abs(ndcg_at_k([3, 1, 2], [3], k=3) - 1.0) < 1e-9

def test_did_recovers_elasticity():
    t0 = 60
    df = simulate_sales(seed=42)
    d = df[df["title"].isin(eligible_titles(df, t0))]
    fiction = d[d["genre"] == "fiction"]["title"].unique()
    rng = np.random.default_rng(0)
    treated = rng.choice(fiction, size=len(fiction) // 2, replace=False)
    d = apply_price_cut(d, treated, t0, cut=0.15)
    est = did_elasticity(d, treated, t0)
    assert abs(est - GENRE_ELASTICITY["fiction"]) < 0.25