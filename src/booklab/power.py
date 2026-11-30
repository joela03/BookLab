import numpy as np
from scipy import stats
from statsmodels.stats.power import TTestIndPower

def n_per_arm(delta, sigma, alpha=0.05, power=0.8):
    effect_size = delta / sigma                       # Cohen's d
    return TTestIndPower().solve_power(effect_size=effect_size, alpha=alpha,
                                       power=power, alternative="two-sided")

def mde(n, sigma, alpha=0.05, power=0.8):
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    return (z_a + z_b) * sigma * np.sqrt(2 / n)

def simulated_power(delta, sigma, n, alpha=0.05, n_sims=2000, seed=0):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_sims):
        control = rng.normal(0, sigma, n)
        treat = rng.normal(delta, sigma, n)
        if stats.ttest_ind(treat, control).pvalue < alpha:
            hits += 1
    return hits / n_sims

# Validate the formula with the simulation
n = n_per_arm(0.158, 0.5)
print(n) # ~ 159 title weeks per arm needed
print(simulated_power(0.158, 0.5, int(n))) # ~ simulation detects the effect 80% of the time matching the formula