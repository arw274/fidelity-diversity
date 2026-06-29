import contextlib
import os

import numpy as np
import torch
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.mixture import GaussianMixture

from mixing_measure import MixingMeasure


# ---------------------------------------------------------------------------
# Farthest-point sampling
# ---------------------------------------------------------------------------

def _fps(X, k):
    """Return (centers, weights) via farthest-point sampling."""
    if isinstance(X, np.ndarray):
        X = torch.from_numpy(X)
    X = X.float()
    n = X.shape[0]

    idx = torch.randint(0, n, (1,))
    centers = [X[idx]]
    dist = torch.cdist(X, centers[0]).squeeze()

    for _ in range(1, k):
        idx = torch.argmax(dist)
        new_center = X[idx:idx+1]
        centers.append(new_center)
        dist = torch.minimum(dist, torch.cdist(X, new_center).squeeze())

    Z = torch.cat(centers, dim=0)
    assign = torch.argmin(torch.cdist(X, Z), dim=1)
    w = torch.bincount(assign, minlength=k).float()
    w /= w.sum()
    return Z.cpu().numpy(), w.cpu().numpy()


# ---------------------------------------------------------------------------
# Fitting functions
# ---------------------------------------------------------------------------

def fit_kmeans(X, k, log_path=os.devnull, random_state=0, n_init=5):
    kmeans = KMeans(
        n_clusters=k, init="k-means++", max_iter=200, tol=1e-4,
        n_init=n_init, verbose=2, random_state=random_state,
    )
    with open(log_path, "w") as f:
        with contextlib.redirect_stdout(f):
            kmeans.fit(X)
    counts = np.bincount(kmeans.labels_, minlength=k)
    weights = counts / counts.sum()
    return MixingMeasure(centers=kmeans.cluster_centers_, weights=weights, name="kmeans")


def fit_gmm(X, ks, ic="bic", log_path=os.devnull, n_init=1, random_state=42):
    """Fit GMM for each k in ks; return the MixingMeasure with the best BIC/AIC."""
    best_mm, best_ic = None, np.inf
    for k in ks:
        gmm = GaussianMixture(
            n_components=k, covariance_type="spherical", reg_covar=1e-4,
            max_iter=200, n_init=n_init, init_params="kmeans",
            random_state=random_state, verbose=2, verbose_interval=10, tol=1e-4,
        )
        with open(log_path, "a") as f:
            with contextlib.redirect_stdout(f):
                gmm.fit(X.astype(np.float64))
        score = gmm.bic(X) if ic == "bic" else gmm.aic(X)
        print(f"  k={k}  {ic}={score:.1f}")
        if score < best_ic:
            best_ic = score
            best_mm = MixingMeasure(
                centers=gmm.means_, covariances=gmm.covariances_,
                weights=gmm.weights_, name="gmm",
            )
    return best_mm


def fit_fps(X, k, weight_threshold=0.0):
    """
    Farthest-point sampling quantization.

    weight_threshold: drop atoms with weight below this value (useful for
                      removing negligible-mass points; set 0 to keep all).
    """
    Z, w = _fps(X, k)
    if weight_threshold > 0:
        mask = w > weight_threshold
        Z, w = Z[mask], w[mask]
        w = w / w.sum()
    return MixingMeasure(centers=Z, weights=w, name="kmeans")


def fit_hdbscan(X, min_cluster_size=10):
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size, metric="euclidean", max_cluster_size=200,
    )
    labels = clusterer.fit_predict(X)
    centroids, weights = [], []
    for l in set(labels):
        pts = X[labels == l]
        if l != -1:
            centroids.append(pts.mean(axis=0))
            weights.append(len(pts))
        else:
            centroids.extend(pts)
            weights.extend(np.ones(len(pts)))
    centroids = np.array(centroids)
    weights = np.array(weights, dtype=float)
    weights /= weights.sum()
    return MixingMeasure(centers=centroids, weights=weights, name="kmeans")


def fit_empirical(X):
    return MixingMeasure(
        centers=X, weights=np.ones(len(X)) / len(X), name="embeds",
    )


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

def quantize(X, method, k, ks=None, ic="bic", log_path=os.devnull):
    """
    Fit a discrete measure approximating the distribution of embeddings X.

    Args:
        X       : (n, d) float array of embeddings
        method  : 'kmeans' | 'gmm' | 'fps' | 'hdbscan' | 'empirical'
        k       : number of atoms (or min_cluster_size for hdbscan)
        ks      : list of k values for GMM model selection (overrides k)
        ic      : 'bic' or 'aic' — information criterion for GMM selection
        log_path: file to capture verbose sklearn output (default: discard)

    Returns:
        MixingMeasure
    """
    if method == "kmeans":
        return fit_kmeans(X, k, log_path=log_path)
    elif method == "gmm":
        return fit_gmm(X, ks if ks is not None else [k], ic=ic, log_path=log_path)
    elif method == "fps":
        return fit_fps(X, k)
    elif method == "hdbscan":
        return fit_hdbscan(X, min_cluster_size=k)
    elif method == "empirical":
        return fit_empirical(X)
    else:
        raise ValueError(
            f"Unknown quantization method: {method!r}. "
            "Choose from: kmeans, gmm, fps, hdbscan, empirical"
        )
