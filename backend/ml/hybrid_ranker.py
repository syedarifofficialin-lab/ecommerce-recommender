"""Hybrid ranker: dynamic alpha blending, MMR diversity re-ranking and explanations."""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import linear_kernel

from app.config import (ALPHA_K, ALPHA_MAX, CANDIDATE_POOL, EVENT_WEIGHTS, MMR_LAMBDA, TOP_K)
from ml.collaborative import CollaborativeFilter
from ml.content_based import ContentBasedFilter
from ml.history_analyzer import analyze_user, user_row, utc_now

VERBS = {"purchase": "purchased", "cart": "added to your cart", "view": "viewed"}


def _norm(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    return (x - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(x, dtype=float)


class HybridRecommender:
    """Serves recommendations from in-memory interactions so live events update profiles instantly."""

    def __init__(self, cf: CollaborativeFilter, cbf: ContentBasedFilter, products: pd.DataFrame,
                 interactions: pd.DataFrame) -> None:
        self.cf, self.cbf = cf, cbf
        self.products = products.reset_index(drop=True)
        self.item_ids = self.products["id"].to_numpy()
        self.item_index = {int(i): n for n, i in enumerate(self.item_ids)}
        self.meta = self.products.to_dict("records")
        self.interactions = interactions[["user_id", "product_id", "event_type", "timestamp"]].reset_index(drop=True)

    # ---- state -------------------------------------------------------------------------------
    def add_event(self, user_id: int, product_id: int, event_type: str, timestamp: pd.Timestamp | None = None) -> None:
        """Append a live event (no retraining needed: profile is recomputed per request)."""
        row = pd.DataFrame([dict(user_id=user_id, product_id=product_id, event_type=event_type,
                                 timestamp=timestamp or utc_now())])
        self.interactions = pd.concat([self.interactions, row], ignore_index=True)

    def user_events(self, user_id: int) -> pd.DataFrame:
        return self.interactions[self.interactions["user_id"] == user_id]

    def _item(self, idx: int) -> dict:
        m = self.meta[idx]
        return dict(product_id=int(m["id"]), name=m["name"], category=m["category"], brand=m["brand"],
                    price=float(m["price"]), price_tier=m["price_tier"])

    # ---- recommend ---------------------------------------------------------------------------
    def recommend(self, user_id: int, k: int = TOP_K, strategy: str = "hybrid", now: pd.Timestamp | None = None,
                  diversify: bool = True) -> dict:
        """strategy: hybrid | cf | cbf | popular. Cold-start users always get popularity."""
        now = now if now is not None else utc_now()
        ev = self.user_events(user_id)
        n = len(ev)
        n_items = len(self.item_ids)
        zeros = np.zeros(n_items)
        if n == 0 or strategy == "popular":
            cf_s = cbf_s = zeros
            final, alpha = _norm(self.cf.popularity_scores()), 0.0
            mode = "cold_start" if n == 0 else "popular"
            row = None
        else:
            row = user_row(ev, self.item_index, now)
            cf_s = _norm(np.clip(self.cf.score(row), 0, None))
            cbf_s = _norm(self.cbf.score(row))
            alpha = {"cf": 1.0, "cbf": 0.0}.get(strategy, min(ALPHA_MAX, n / (n + ALPHA_K)))
            final, mode = alpha * cf_s + (1 - alpha) * cbf_s, strategy
        final = final.copy()
        bought = [self.item_index[p] for p in ev.loc[ev["event_type"] == "purchase", "product_id"] if p in self.item_index]
        final[bought] = -np.inf
        cand = np.argsort(-final)[:CANDIDATE_POOL]
        cand = cand[np.isfinite(final[cand])]
        chosen = self._mmr(cand, final, k) if diversify and strategy == "hybrid" and mode == "hybrid" else list(cand[:k])
        reasons = self._explain(chosen, ev, cf_s, cbf_s, mode, now)
        items = []
        for idx, rs in zip(chosen, reasons):
            items.append(dict(self._item(int(idx)), score=round(float(final[idx]), 4),
                              cf_score=round(float(cf_s[idx]), 4), cbf_score=round(float(cbf_s[idx]), 4), reasons=rs))
        return dict(user_id=user_id, mode=mode, alpha=round(float(alpha), 3), n_events=int(n), items=items)

    def _mmr(self, cand: np.ndarray, score: np.ndarray, k: int) -> list[int]:
        """Maximal Marginal Relevance over TF-IDF item similarity."""
        if len(cand) <= k:
            return [int(c) for c in cand]
        sim = linear_kernel(self.cbf.matrix[cand])
        sel = [0]
        while len(sel) < k:
            rest = [i for i in range(len(cand)) if i not in sel]
            vals = [MMR_LAMBDA * score[cand[i]] - (1 - MMR_LAMBDA) * sim[i, sel].max() for i in rest]
            sel.append(rest[int(np.argmax(vals))])
        return [int(cand[i]) for i in sel]

    def _explain(self, chosen: list[int], ev: pd.DataFrame, cf_s: np.ndarray, cbf_s: np.ndarray,
                 mode: str, now: pd.Timestamp) -> list[list[str]]:
        if mode in ("cold_start", "popular") or ev.empty:
            return [["Trending with shoppers right now" if mode == "cold_start" else "Popular across the store"]
                    for _ in chosen]
        w = ev["event_type"].map(EVENT_WEIGHTS)
        hist = ev.assign(w=w).sort_values("w").drop_duplicates("product_id", keep="last")
        hist = hist[hist["product_id"].isin(self.item_index)]
        h_idx = np.array([self.item_index[int(p)] for p in hist["product_id"]])
        h_w = hist["w"].to_numpy()
        h_type = hist["event_type"].tolist()
        sims = linear_kernel(self.cbf.matrix[chosen], self.cbf.matrix[h_idx]) * (1 + 0.2 * h_w)
        top_cats = [c["category"] for c in analyze_user(ev, self.products, now)["top_categories"][:2]]
        out = []
        for r, idx in enumerate(chosen):
            rs, j = [], int(np.argmax(sims[r]))
            if sims[r, j] > 0.05:
                rs.append(f"Similar to '{self.meta[h_idx[j]]['name']}' which you {VERBS[h_type[j]]}")
            if self.meta[idx]["category"] in top_cats:
                rs.append(f"Matches your interest in {self.meta[idx]['category']}")
            if cf_s[idx] > 0.5 and cf_s[idx] >= cbf_s[idx]:
                rs.append("Shoppers with similar taste liked this")
            out.append(rs or ["Recommended based on your browsing history"])
        return out

    def similar_items(self, product_id: int, k: int = TOP_K) -> list[dict]:
        """Item-to-item similarity: 0.6 content + 0.4 collaborative latent similarity."""
        if product_id not in self.item_index:
            raise KeyError(product_id)
        idx = self.item_index[product_id]
        s = 0.6 * self.cbf.similar(idx) + 0.4 * np.clip(self.cf.item_similarity(idx), 0, None)
        s[idx] = -np.inf
        return [dict(self._item(int(i)), similarity=round(float(s[i]), 4)) for i in np.argsort(-s)[:k]]
