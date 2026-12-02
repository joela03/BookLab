from pathlib import Path
import numpy as np
import pandas as pd

JUNK_TAGS = {"to-read", "currently-reading", "favorites", "favourites", "books-i-own", "owned",
             "default", "kindle", "ebook", "ebooks", "library", "audiobook", "audiobooks",
             "owned-books", "my-books", "to-buy", "wish-list", "i-own", "audio", "e-book"}

def load_goodbooks(data_dir="data", n_users=3000, min_ratings=20, seed=0):
    data_dir = Path(data_dir)
    books = pd.read_csv(data_dir / "books.csv").sort_values("book_id").reset_index(drop=True)
    book_to_i = {b: i for i, b in enumerate(books["book_id"])}     # row order == item index
    ratings = pd.read_csv(data_dir / "ratings.csv")
    counts = ratings.groupby("user_id").size()
    eligible = counts[counts >= min_ratings].index.to_numpy()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(eligible, size=min(n_users, len(eligible)), replace=False)
    ratings = ratings[ratings["user_id"].isin(chosen)].copy()
    ratings["u"] = ratings["user_id"].astype("category").cat.codes
    ratings["i"] = ratings["book_id"].map(book_to_i)
    return ratings[["u", "i", "rating"]].reset_index(drop=True), books

def build_book_text(books, data_dir="data", n_tags=10):
    data_dir = Path(data_dir)
    bt = pd.read_csv(data_dir / "book_tags.csv").merge(pd.read_csv(data_dir / "tags.csv"), on="tag_id")
    bt = bt[~bt["tag_name"].isin(JUNK_TAGS)]
    bt = bt.sort_values(["goodreads_book_id", "count"], ascending=[True, False])
    top = bt.groupby("goodreads_book_id").head(n_tags)
    tag_text = top.groupby("goodreads_book_id")["tag_name"].apply(lambda s: ", ".join(s))
    return [f"{r.title}. {r.authors}. {tag_text.get(r.goodreads_book_id, '')}" for r in books.itertuples()]