"""Part C: item-based collaborative filtering with mean-centred cosine similarity.

Prediction rule for user u and restaurant i (exactly as specified):
  * u has no training rating            -> global training mean
  * neighbours = restaurants u rated in training with positive similarity to i; keep the (at most) 10 with the
    highest similarity, ties broken by smaller restaurant_id
  * no neighbour                        -> u's mean
  * otherwise                           -> u's mean + sum(sim * u's centred rating) / sum(|sim|)
"""
import numpy as np


class ItemCF:
    def __init__(self, k=10):
        self.k = k

    def fit(self, ratings, n_users, n_items):
        R = np.zeros((n_users, n_items))
        M = np.zeros((n_users, n_items), dtype=bool)
        u, i = ratings["user_id"].to_numpy() - 1, ratings["restaurant_id"].to_numpy() - 1
        R[u, i] = ratings["rating"].to_numpy()
        M[u, i] = True
        self.mask = M
        self.count = M.sum(axis=1)
        self.user_mean = np.where(self.count > 0, R.sum(axis=1) / np.maximum(self.count, 1), 0.0)
        self.global_mean = float(ratings["rating"].mean())
        self.centred = (R - self.user_mean[:, None]) * M          # unrated entries count as 0
        norms = np.sqrt((self.centred ** 2).sum(axis=0))
        denom = np.outer(norms, norms)
        gram = self.centred.T @ self.centred
        self.sim = np.divide(gram, denom, out=np.zeros_like(gram), where=denom > 0)
        np.fill_diagonal(self.sim, 0.0)
        return self

    def predict(self, user_id, item_id):
        u, i = user_id - 1, item_id - 1
        if self.count[u] == 0:
            return self.global_mean
        rated = np.flatnonzero(self.mask[u])
        rated = rated[rated != i]
        sims = self.sim[i, rated]
        keep = sims > 0
        if not keep.any():
            return float(self.user_mean[u])
        cand, s = rated[keep], sims[keep]
        top = np.lexsort((cand, -s))[: self.k]                   # highest similarity first, ties -> smaller id
        cand, s = cand[top], s[top]
        return float(self.user_mean[u] + (s * self.centred[u, cand]).sum() / np.abs(s).sum())

    def top_n(self, user_id, n=5, known_mask=None):
        """Top-n unrated restaurants. known_mask: restaurants to exclude (default: those rated in the fitted data)."""
        u = user_id - 1
        known = self.mask[u] if known_mask is None else known_mask
        preds = [(round(self.predict(user_id, i + 1), 6), i + 1) for i in range(self.mask.shape[1]) if not known[i]]
        preds.sort(key=lambda t: (-t[0], t[1]))
        return preds[:n]
