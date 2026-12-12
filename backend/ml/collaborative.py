"""Collaborative filtering: TruncatedSVD matrix factorization with fold-in and popularity fallback."""
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from app.config import SEED, SVD_COMPONENTS


class CollaborativeFilter:
    """Latent-factor model over the user-item implicit feedback matrix."""

    def __init__(self, n_components: int = SVD_COMPONENTS, seed: int = SEED) -> None:
        self.n_components = n_components
        self.seed = seed
        self.svd: TruncatedSVD | None = None
        self.popularity: np.ndarray = np.zeros(0)
        self.item_vectors: np.ndarray = np.zeros((0, 0))

    def fit(self, matrix: sparse.csr_matrix) -> "CollaborativeFilter":
        k = max(2, min(self.n_components, matrix.shape[0] - 1, matrix.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.seed).fit(matrix)
        self.popularity = np.asarray(matrix.sum(axis=0)).ravel()
        self.item_vectors = normalize(self.svd.components_.T)
        return self

    def score(self, row: sparse.csr_matrix) -> np.ndarray:
        """Fold a (1 x items) profile into latent space and reconstruct item scores."""
        assert self.svd is not None, "model not fitted"
        return (self.svd.transform(row) @ self.svd.components_).ravel()

    def popularity_scores(self) -> np.ndarray:
        """Global popularity (cold-start fallback)."""
        return self.popularity

    def item_similarity(self, idx: int) -> np.ndarray:
        """Cosine similarity of one item to all items in latent space."""
        return self.item_vectors @ self.item_vectors[idx]
