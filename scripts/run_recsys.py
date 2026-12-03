import numpy as np, pandas as pd
from booklab.evaluate import load_goodbooks, build_book_text, make_split, evaluate
from booklab.recsys import Popularity, MF, ContentEmbed, Hybrid

ratings, books = load_goodbooks("data", n_users=10000)
n_users, n_items = ratings["u"].nunique(), len(books)
train, test = make_split(ratings)
print(f"{len(train):,} train / {len(test):,} test ratings, {n_users} users, {n_items} books")

pop = Popularity().fit(train, n_items)
mf = MF(n_users, n_items, k=32, epochs=10).fit(
    train["u"].to_numpy(), train["i"].to_numpy(), train["rating"].to_numpy())
content = ContentEmbed().fit(texts=build_book_text(books, "data"))

top=np.argsort(-pop.counts)[:10]
print(books.loc[top, "title"].tolist())
top200 = set(np.argsort(-pop.counts)[:200])
print("share of test items in top 200 popularity:", test["i"].isin(top200).mean())

rng = np.random.default_rng(1)
users = rng.permutation(n_users)
tune_users, report_users = users[:300], users[300:1300]       # tune alpha on different users

best_alpha = max(np.linspace(0, 1, 6),
                 key=lambda a: evaluate(Hybrid(mf, content, a), train, test, tune_users)[1])
print("chosen alpha:", best_alpha)
hybrid = Hybrid(mf, content, best_alpha)

MIN_POS = 20
mask = pop.counts >= MIN_POS
print("candidate books:", mask.sum(), "of", n_items)
print(ratings["u"].nunique(), len(ratings))

head = np.zeros(n_items, bool); head[np.argsort(-pop.counts)[: n_items // 5]] = True
rows = []
for name, m in [("popularity", pop), ("matrix factorisation", mf),
                ("content embeddings", content), ("hybrid", hybrid)]:
    for seg, subset in [("all", None), ("head books", head), ("tail books", ~head)]:
        r, n, cnt = evaluate(m, train, test, report_users, k=10, item_subset=subset)
        rows.append((name, seg, round(r, 4), round(n, 4), cnt))
res = pd.DataFrame(rows, columns=["model", "books", "Recall@10", "NDCG@10", "users"])
print(res.to_string(index=False))
res.to_csv("reports/recsys_results.csv", index=False)