# BookLab

I built this to simulate questions a publisher's data team gets asked: what happens to sales if we change a price, how long would a test need to run, and what should we recommend to readers. The pricing and causal parts use simulated sales data, so I know the true answers and can check whether my methods find them. The recommender uses the public Goodbooks-10k ratings.

None of the sales data here is real. Everything in sections 1 to 4 is simulated.

## 1. Simulated sales data

`src/booklab/simulate.py` generates weekly sales for 300 titles over 104 weeks. Log units sold for title i in week t is:

```
ln(units) = α_i + ε_genre · ln(price) + 0.3·sin(2πt/52) − 0.02·weeks_since_launch + 0.4·marketing + noise
```

Each title has its own baseline popularity, and each genre has a true price elasticity: fiction −1.2, thriller −1.8, children's −0.8, non-fiction −1.0. Prices are a base price between £6 and £20, with occasional discounts of 10 to 30%. Marketing pushes happen in about a quarter of weeks, and discounts are more likely in those weeks (10% chance normally, 40% during a push). I did that on purpose, so that a model which ignores marketing would blame the discount for sales that marketing caused.

Other settings: baseline popularity is Normal(8, 0.7), noise is Normal(0, 0.25) on the log scale, titles launch at staggered dates, and the seed is 42.

My first version used a much lower baseline popularity, which pushed expected sales for expensive titles below one unit. I rounded sales to whole numbers with a floor of 1, so most of those titles ended up at exactly 1 and the price signal disappeared. The estimated elasticities all collapsed towards zero (thrillers came out at +0.05 instead of −1.8). Raising the baseline fixed it, and about 1.25% of rows still sit at the floor.

## 2. Price elasticity

`src/booklab/elasticity.py` fits a log-log regression, where the coefficient on log price is the elasticity. It uses title fixed effects (so each title is compared with itself), controls for marketing and season, a separate price coefficient for each genre, and standard errors clustered by title.

| Genre | True | Estimate | 95% interval |
|---|---|---|---|
| Fiction | −1.20 | −1.19 | −1.36 to −1.02 |
| Thriller | −1.80 | −1.77 | −1.92 to −1.62 |
| Non-fiction | −1.00 | −0.90 | −1.05 to −0.75 |
| Children's | −0.80 | −0.73 | −0.89 to −0.57 |

All four true values sit inside their intervals. The intervals are about 0.3 wide, so thrillers and children's titles can be told apart but fiction and non-fiction can't.

When I leave out the marketing control and fit one pooled elasticity, I get −1.74 (−1.86 to −1.63), while the true average is about −1.2. The interval doesn't come near the truth. Promotions and marketing happen together, so without the control the model makes demand look more price-sensitive than it is.

## 3. How long would a price test need to run?

`src/booklab/power.py`. To detect a 10% price cut when the true elasticity is −1.5, the effect on log units is about 0.158. With a standard deviation of 0.5 in log units, a test at 5% significance with 80% power needs about 159 title-weeks per arm. I checked this by simulating 2,000 experiments of that size, and the effect was detected 80.1% of the time, which matches the formula.

![Power curves](reports/figures/power_curve.png)

This treats every title-week as independent. Weeks within a title are correlated, and a real test would randomise by title, so more data is needed. With an assumed correlation of 0.3 and 10 weeks per title, the sample has to be about 3.7 times larger, roughly 585 title-weeks (about 59 titles) per arm. The 0.3 and the standard deviation are assumptions. In practice they would come from past data.

## 4. Estimating an effect without an experiment

`src/booklab/causal.py` uses difference-in-differences. I applied a 15% price cut to a random half of the fiction titles from week 60 and compared them with untreated titles before and after, with title and week fixed effects. Only titles on sale for at least 12 weeks before the cut were used (267 of the 300, 58 of them fiction).

The estimated elasticity, taken as the effect on log units divided by the effect on log price, was −1.20, against a true value of −1.2.

![Event study](reports/figures/event_study.png)

The event study plot shows the gap between treated and untreated titles by week. Before the cut there is no clear trend and every interval includes zero. After the cut it rises. Single weeks are noisy, so I trust the pooled estimate more. Week −1 is the reference, and weeks further than 12 from the cut are pooled into the end points. Parallel trends holds by construction in this simulation, which wouldn't be guaranteed with real data.

## 5. Book recommender

Code is in `src/booklab/recsys.py`, `evaluate.py` and `metrics.py`, and `scripts/run_recsys.py` runs it.

I used [Goodbooks-10k](https://www.kaggle.com/datasets/zygmunt/goodbooks-10k) (Zygmunt Zając). The data isn't in this repo, so download it into `data/`. I sampled 3,000 users with at least 20 ratings, giving 130,316 training and 18,392 test ratings over 10,000 books. The data has no timestamps, so for each user I held out a random 20% of their positive ratings (4 stars or more). Books a user already rated in training are never recommended.

I compared four models:
- **Popularity**: recommend the most positively rated books overall.
- **Matrix factorisation**: written from scratch with numpy, 32 factors per user and book plus biases, trained with SGD.
- **Content embeddings**: sentence-transformer (`all-MiniLM-L6-v2`) embeddings of title, authors and top tags, with a user's taste as the average of the books they liked.
- **Hybrid**: a weighted blend of the two. I tuned the weight on 300 separate users, and it chose 0, so the hybrid is the same as the content model here.

Results on 999 held-out users, top 10 recommendations ("head" is the 20% most-rated books):

| Model | Books | Recall@10 | NDCG@10 |
|---|---|---|---|
| Popularity | all | 0.0010 | 0.0011 |
| Popularity | head | 0.0035 | 0.0024 |
| Popularity | tail | 0.0000 | 0.0000 |
| Matrix factorisation | all | 0.0017 | 0.0018 |
| Matrix factorisation | head | 0.0064 | 0.0043 |
| Matrix factorisation | tail | 0.0005 | 0.0004 |
| Content embeddings | all | 0.0734 | 0.0635 |
| Content embeddings | head | 0.0724 | 0.0453 |
| Content embeddings | tail | 0.0732 | 0.0561 |
| Hybrid | all | 0.0734 | 0.0635 |

Popularity does terribly, and the reason is the data. This copy of Goodbooks caps every book at about 100 ratings (mean 98.2, minimum 8), so no book is much more popular than another. The 200 most-rated books make up only 2.8% of the held-out ratings, against 2% if popularity were completely flat. That means the popularity baseline is close to random here, and these numbers shouldn't be compared with results from datasets where popularity is skewed.

Content embeddings are far ahead. I think a lot of that comes from series and authors, since the text includes title and author, so it mostly finds the next book in a series. I haven't yet tried a version with tags only to see how much is left without that. Matrix factorisation didn't help, which makes sense because it is trained to predict ratings rather than rank books.

## Limitations

The sales data is simulated, so there is no competition between titles, elasticity is constant within a genre, and parallel trends holds by design. Each result comes from a single simulated dataset, and I haven't repeated it over many seeds to check that the intervals contain the truth about 95% of the time. The recommender uses a 3,000-user sample and a random hold-out rather than a time-based split.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

On macOS the editable install sometimes isn't picked up (a hidden `.pth` file), in which case run scripts with `PYTHONPATH=src`. For the recommender, put `books.csv`, `ratings.csv`, `book_tags.csv` and `tags.csv` in `data/` and run `python scripts/run_recsys.py`.

## Still to do

Tags-only content model, a repeat over many seeds to check interval coverage, synthetic control, more tests and a CI workflow.