"""Content-based filtering: TF-IDF (1,2)-grams + cosine similarity + Gaussian price affinity."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.preprocessing import normalize

from app.config import PRICE_SIGMA, PRICE_WEIGHT


class ContentBasedFilter:
    """Scores items by similarity to a weighted user profile of item text features."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix: sparse.csr_matrix | None = None
        self.log_price: np.ndarray = np.zeros(0)

    def fit(self, products: pd.DataFrame) -> "ContentBasedFilter":
        text = (products["name"] + " " + (products["category"] + " ") * 2 + products["brand"] + " "
                + products["description"])
        self.matrix = self.vectorizer.fit_transform(text).tocsr()
        self.log_price = np.log1p(products["price"].to_numpy(dtype=float))
        return self

    def score(self, row: sparse.csr_matrix) -> np.ndarray:
        """Cosine similarity to the weighted profile, modulated by price-tier affinity."""
        assert self.matrix is not None, "model not fitted"
        if row.nnz == 0:
            return np.zeros(self.matrix.shape[0])
        profile = normalize(row @ self.matrix)
        sims = (self.matrix @ profile.T).toarray().ravel()
        mu = np.average(self.log_price[row.indices], weights=row.data)
        affinity = np.exp(-((self.log_price - mu) ** 2) / (2 * PRICE_SIGMA ** 2))
        return sims * ((1 - PRICE_WEIGHT) + PRICE_WEIGHT * affinity)

    def similar(self, idx: int) -> np.ndarray:
        """Cosine similarity of one item to all items."""
        assert self.matrix is not None
        return linear_kernel(self.matrix[idx], self.matrix).ravel()
