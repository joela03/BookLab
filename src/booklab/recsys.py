from pathlib import Path
import numpy as np

def recommend(scores, seen_idx, k=10):
    scores = np.asarray(scores, dtype=float).copy()
    scores[np.asarray(seen_idx, dtype=int)] = -np.inf        # never recommend seen books
    return np.argsort(-scores)[:k]

def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-9)

class Popularity:
    def fit(self, train, n_items, pos_threshold=4):
        pos = train[train["rating"] >= pos_threshold]
        self.counts = np.bincount(pos["i"].to_numpy(), minlength=n_items).astype(float)
        return self
    def score(self, user, liked_idx=None):
        return self.counts

# Matrix factorisation model
class MF:
    def __init__(self, n_users, n_items, k=32, lr=0.01, reg=0.05, epochs=20, seed=0):
        self.seed=seed
        rng = np.random.default_rng(seed)
        self.P = rng.normal(0, 0.1, (n_users, k))     # user factors
        self.Q = rng.normal(0, 0.1, (n_items, k))     # item factors
        self.bu = np.zeros(n_users); self.bi = np.zeros(n_items)
        self.lr, self.reg, self.epochs = lr, reg, epochs

    def fit(self, u, i, r):                             # arrays of user ids, item ids, ratings
        u, i, r = np.asarray(u), np.asarray(i), np.asarray(r, dtype=float)
        self.mu = r.mean()
        rng = np.random.default_rng(self.seed+ 1)
        for ep in range(self.epochs):
            for idx in rng.permutation(len(r)):         # shuffle each epoch
                a, b = u[idx], i[idx]
                pred = self.mu + self.bu[a] + self.bi[b] + self.P[a] @ self.Q[b]
                e = r[idx] - pred
                pa = self.P[a].copy()                    # copy so both updates use old values
                self.P[a] += self.lr * (e * self.Q[b] - self.reg * self.P[a])
                self.Q[b] += self.lr * (e * pa - self.reg * self.Q[b])
                self.bu[a] += self.lr * (e - self.reg * self.bu[a])
                self.bi[b] += self.lr * (e - self.reg * self.bi[b])
        return self

    def score(self, user, liked_idx=None):                              # scores for all items
        return self.mu + self.bu[user] + self.bi + self.Q @ self.P[user]

class ContentEmbed:
    def __init__(self, model_name="all-MiniLM-L6-v2", cache="data/embeddings.npy"):
        self.model_name, self.cache = model_name, Path(cache)

    def fit(self, texts):
        if self.cache.exists():
            self.emb = np.load(self.cache)               # reuse saved embeddings
        else:
            from sentence_transformers import SentenceTransformer   # import only when needed
            model = SentenceTransformer(self.model_name)
            self.emb = model.encode(texts, normalize_embeddings=True)
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(self.cache, self.emb)
        return self

    def score(self, user, liked_idx):
        if len(liked_idx) == 0:
            return np.zeros(len(self.emb))
        return self.emb @ self.emb[liked_idx].mean(axis=0)                        # cosine, since vectors are unit length

class Hybrid:
    def __init__(self, mf, content, alpha=0.5):
        self.mf, self.content, self.alpha = mf, content, alpha
    def score(self, user, liked_idx):
        return (self.alpha * zscore(self.mf.score(user))
                + (1 - self.alpha) * zscore(self.content.score(user, liked_idx)))