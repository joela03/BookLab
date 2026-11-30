# BookLab: price elasticity estimation on simulated publishing sales.

## Question: how much does demand change when a book's price changes, and what goes wrong if you ignore that promotions coincide with marketing.


## How the data is generated

All sales data is **simulated**. The true price elasticities are known which allows me to test of the estimator recovers the,. (`src/booklab/simulate.py`)

For title *i* in week *t*, log units sold is:

```
ln(units_it) = α_i + ε_genre(i) · ln(price_it) + 0.3·sin(2πt/52) − 0.01·weeks_since_launch + θ·marketing_it + noise
```

| Setting | Value |
|---|---|
| Titles / weeks | 300 titles, 104 weeks (titles launch at staggered dates) |
| Baseline popularity α_i | Normal(8.0, 0.7) per title |
| Base price | Uniform £6 to £20, with promotional discounts of 0%, 10%, 20% or 30% |
| True elasticity by genre | Fiction −1.2, Thriller −1.8, Children −0.8, Non-fiction −1.0 |
| Marketing effect θ | 0.4 (weekly marketing push, probability 0.25) |
| Noise | Normal(0, 0.25) on the log scale |
| Seed | 42 |

**Deliberate confounding.** Promotions are more likely in weeks with a marketing push (10% chance without, 40% with). A model that ignores marketing will therefore attribute some of marketing's boost to the price cut. This is the trap the estimator has to avoid.

## Method

Elasticity is estimated with a log-log regression (`src/booklab/elasticity.py`):

- **Log-log specification.** The coefficient on ln(price) is the price elasticity, so a 10% price cut changes units by a factor of 0.9^β.
- **Title fixed effects.** Each title is compared with itself at different prices. This removes permanent differences such as one title being more popular than another.
- **Controls.** Marketing and a seasonal term. Genre-specific price coefficients give one elasticity per genre.
- **Clustered standard errors.** Weekly observations for the same title are correlated, so standard errors are clustered by title. Without this, intervals would be too narrow.

I fit two models to show the effect of the confounder:

1. **Naive:** one pooled elasticity, no marketing control.
2. **Full:** genre-specific elasticities with marketing and seasonality controls.
