"""Behavior analytics: implicit-feedback weights, exponential time decay, user profiles."""
import numpy as np
import pandas as pd
from scipy import sparse

from app.config import EVENT_WEIGHTS, HALF_LIFE_DAYS


def utc_now() -> pd.Timestamp:
    """Naive UTC timestamp."""
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def event_weights(df: pd.DataFrame, now: pd.Timestamp) -> np.ndarray:
    """Implicit weight per event: event-type weight * 0.5^(age_days / half_life)."""
    days = (now - df["timestamp"]).dt.total_seconds().to_numpy() / 86400.0
    base = df["event_type"].map(EVENT_WEIGHTS).to_numpy(dtype=float)
    return base * 0.5 ** (np.clip(days, 0, None) / HALF_LIFE_DAYS)


def build_matrix(df: pd.DataFrame, user_index: dict[int, int], item_index: dict[int, int],
                 now: pd.Timestamp) -> sparse.csr_matrix:
    """Users x items CSR matrix of log1p(summed decayed weights)."""
    shape = (len(user_index), len(item_index))
    if df.empty:
        return sparse.csr_matrix(shape)
    rows = df["user_id"].map(user_index).to_numpy()
    cols = df["product_id"].map(item_index).to_numpy()
    mat = sparse.coo_matrix((event_weights(df, now), (rows, cols)), shape=shape).tocsr()
    mat.data = np.log1p(mat.data)
    return mat


def user_row(events: pd.DataFrame, item_index: dict[int, int], now: pd.Timestamp) -> sparse.csr_matrix:
    """1 x items weighted profile vector for a single user's events."""
    return build_matrix(events.assign(user_id=0), {0: 0}, item_index, now)


def analyze_user(events: pd.DataFrame, products: pd.DataFrame, now: pd.Timestamp) -> dict:
    """Aggregate a user's history into category/brand/price statistics."""
    out = dict(total_events=int(len(events)), event_counts={"view": 0, "cart": 0, "purchase": 0},
               avg_price=0.0, preferred_price_tier=None, top_categories=[], top_brands=[], recent_activity=[])
    if events.empty:
        return out
    cols = ["id", "name", "category", "brand", "price", "price_tier"]
    df = events.assign(w=event_weights(events, now)).merge(products[cols], left_on="product_id", right_on="id")
    for k, v in df["event_type"].value_counts().items():
        out["event_counts"][str(k)] = int(v)
    out["avg_price"] = round(float(np.average(df["price"], weights=df["w"])), 2)
    out["preferred_price_tier"] = str(df.groupby("price_tier")["w"].sum().idxmax())
    cat = df.groupby("category")["w"].sum().sort_values(ascending=False)
    out["top_categories"] = [dict(category=str(c), weight=round(float(w), 3), share=round(float(w / cat.sum()), 3))
                             for c, w in cat.head(5).items()]
    br = df.groupby("brand")["w"].sum().sort_values(ascending=False).head(5)
    out["top_brands"] = [dict(brand=str(b), weight=round(float(w), 3)) for b, w in br.items()]
    recent = df.sort_values("timestamp", ascending=False).head(8)
    out["recent_activity"] = [dict(product_id=int(r.product_id), name=str(r.name), category=str(r.category),
                                   event_type=str(r.event_type), timestamp=r.timestamp.isoformat())
                              for r in recent.itertuples()]
    return out
