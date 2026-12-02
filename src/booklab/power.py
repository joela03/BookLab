import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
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

def power_curve_plot(elasticity=-1.5, sigma=0.5, cuts=(0.05, 0.10, 0.15),
                     n_max=600, path="reports/figures/power_curve.png"):
    analysis = TTestIndPower()
    ns = np.arange(10, n_max + 1, 5)                 # sample sizes to evaluate
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for cut in cuts:
        delta = abs(elasticity * np.log(1 - cut))    # effect in log units
        d = delta / sigma                            # Cohen's d
        power = [analysis.power(effect_size=d, nobs1=n, alpha=0.05,
                                alternative="two-sided") for n in ns]
        ax.plot(ns, power, label=f"{int(cut * 100)}% price cut (effect = {delta:.3f})")
    ax.axhline(0.8, color="grey", linestyle="--", linewidth=1)   # 80% power target
    ax.set_xlabel("Title-weeks per arm")
    ax.set_ylabel("Power")
    ax.set_title("Sample size needed to detect a price cut")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return fig

# Validate the formula with the simulation
if __name__ == "__main__":
    n = n_per_arm(0.158, 0.5)
    print(n) # ~ 159 title weeks per arm needed
    print(simulated_power(0.158, 0.5, int(n))) # ~ simulation detects the effect 80% of the time matching the formula

    # Run plot
    power_curve_plot()