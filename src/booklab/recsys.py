import numpy as np

# Matrix factorisation model
class MF:
    def __init__(self, n_users, n_items, k=32, lr=0.01, reg=0.05, epochs=20, seed=0):
        rng = np.random.default_rng(seed)
        self.P = rng.normal(0, 0.1, (n_users, k))     # user factors
        self.Q = rng.normal(0, 0.1, (n_items, k))     # item factors
        self.bu = np.zeros(n_users); self.bi = np.zeros(n_items)
        self.lr, self.reg, self.epochs = lr, reg, epochs

    def fit(self, u, i, r):                             # arrays of user ids, item ids, ratings
        self.mu = r.mean()
        rng = np.random.default_rng(1)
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

    def score(self, user):                              # scores for all items
        return self.mu + self.bu[user] + self.bi + self.Q @ self.P[user]