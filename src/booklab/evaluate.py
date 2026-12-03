from pathlib import Path
import numpy as np
import pandas as pd
from booklab.metrics import recall_at_k, ndcg_at_k
from booklab.recsys import recommend

JUNK_TAGS = {"to-read", "currently-reading", "favorites", "favourites", "books-i-own", "owned",
             "default", "kindle", "ebook", "ebooks", "library", "audiobook", "audiobooks",
             "owned-books", "my-books", "to-buy", "wish-list", "i-own", "audio", "e-book"}

def load_goodbooks(data_dir="data", n_users=10000, min_ratings=20, seed=0):
    data_dir = Path(data_dir)
    books = pd.read_csv(data_dir / "books.csv")
    key = "id" if "id" in books.columns else "book_id"                  # the id that ratings.csv uses
    gr_col = "goodreads_book_id" if "goodreads_book_id" in books.columns else "book_id"  # the id book_tags.csv uses
    books = books.sort_values(key).reset_index(drop=True)
    book_to_i = {b: i for i, b in enumerate(books[key])}
    ratings = pd.read_csv(data_dir / "ratings.csv")
    counts = ratings.groupby("user_id").size()
    eligible = counts[counts >= min_ratings].index.to_numpy()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(eligible, size=min(n_users, len(eligible)), replace=False)
    ratings = ratings[ratings["user_id"].isin(chosen)].copy()
    ratings["i"] = ratings["book_id"].map(book_to_i)
    print("ratings with unknown book:", ratings["i"].isna().sum())   # temporary check
    ratings = ratings.dropna(subset=["i"]).copy()
    ratings["i"] = ratings["i"].astype(int)
    ratings["u"] = ratings["user_id"].astype("category").cat.codes   # after dropping, so ids stay contiguous
    return ratings[["u", "i", "rating"]].reset_index(drop=True), books

def build_book_text(books, data_dir="data", n_tags=10):
    data_dir = Path(data_dir)
    gr_col = "goodreads_book_id" if "goodreads_book_id" in books.columns else "book_id"

    bt = pd.read_csv(data_dir / "book_tags.csv").merge(pd.read_csv(data_dir / "tags.csv"), on="tag_id")
    bt = bt[~bt["tag_name"].isin(JUNK_TAGS)]
    bt = bt.sort_values(["goodreads_book_id", "count"], ascending=[True, False])
    top = bt.groupby("goodreads_book_id").head(n_tags)
    tag_text = top.groupby("goodreads_book_id")["tag_name"].apply(lambda s: ", ".join(s))

    return [f"{title}. {authors}. {tag_text.get(gid, '')}"
            for title, authors, gid in zip(books["title"], books["authors"], books[gr_col])]

def make_split(ratings, test_frac=0.2, seed=0, pos_threshold=4):
    """Hold out ~20% of each user's positive ratings (at least 1). Everything else is train."""
    rng = np.random.default_rng(seed)
    r = ratings.copy()
    r["rand"] = rng.random(len(r))
    pos = r[r["rating"] >= pos_threshold]
    g = pos.groupby("u")["rand"]
    rank, n = g.rank(method="first"), g.transform("size")
    test_idx = rank.index[rank <= np.maximum(1, np.floor(test_frac * n))]
    return r.drop(test_idx).drop(columns="rand"), r.loc[test_idx].drop(columns="rand")

def evaluate(model, train, test, users, k=10, item_subset=None, pos_threshold=4):
    seen = train.groupby("u")["i"].apply(lambda s: s.to_numpy()).to_dict()
    liked = (train[train["rating"] >= pos_threshold]
             .groupby("u")["i"].apply(lambda s: s.to_numpy()).to_dict())
    relevant = test.groupby("u")["i"].apply(list).to_dict()
    empty = np.array([], dtype=int)
    rec, ndcg = [], []
    for u in users:
        rel = relevant.get(u, [])
        if item_subset is not None:                          
            rel = [i for i in rel if item_subset[i]]
        if not rel:
            continue
        scores = model.score(u, liked.get(u, empty))
        top = recommend(scores, seen.get(u, empty), k)
        rec.append(recall_at_k(top, rel, k)); ndcg.append(ndcg_at_k(top, rel, k))
    return float(np.mean(rec)), float(np.mean(ndcg)), len(rec)