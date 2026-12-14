"""Part C: K-Means helpers and the Dunn index computed from its definition."""
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans


def dunn_index(X, labels):
    """min distance between points of DIFFERENT clusters / max distance between two points of the SAME cluster."""
    D = squareform(pdist(X))
    same = labels[:, None] == labels[None, :]
    max_intra = D[same].max()                 # diagonal zeros are harmless for a maximum
    min_inter = D[~same].min()
    return float(min_inter / max_intra)


def kmeans_fit(X, k, seed=42):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
