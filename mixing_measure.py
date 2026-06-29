import numpy as np
from typing import Tuple


class MixingMeasure:
    """
    A discrete measure: atom locations (centers), probability masses (weights),
    and optional covariances. The `name` field controls metric computation:
    'gmm' uses Euclidean cost over (mean, covariance) parameter space,
    all others use Euclidean cost on centers only.
    'embeds' additionally triggers Sinkhorn approximation for large point clouds.
    """

    def __init__(self, centers: np.ndarray, weights: np.ndarray,
                 covariances: np.ndarray = None, name: str = ""):
        self.centers = np.array(centers)
        self.weights = np.array(weights) / np.sum(weights)
        self.covariances = None if covariances is None else np.asarray(covariances)
        self.name = name
        self.n_components, self.n_features = self.centers.shape

    def get_atoms(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (centers, covariances, weights). Covariances is None for non-GMM measures."""
        return self.centers, self.covariances, self.weights

    def save(self, path):
        np.savez(path, centers=self.centers, weights=self.weights,
                 covariances=self.covariances, name=self.name)
