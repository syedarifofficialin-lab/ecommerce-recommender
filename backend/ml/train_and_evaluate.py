"""Seed DB, temporal-split evaluation, final training and artifact serialization."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from app.config import (ARTIFACT_DIR, DB_PATH, MATRIX_PATH, METRICS_PATH, MODEL_PATH, N_PRODUCTS, N_USERS, SEED,
                        TOP_K)
from app.database import Base, engine
from app import models  # noqa: F401  (register tables)
from ml.collaborative import CollaborativeFilter
from ml.content_based import ContentBasedFilter
from ml.data_generator import generate_dataset
from ml.history_analyzer import build_matrix, utc_now
from ml.hybrid_ranker import HybridRecommender


def seed_database(users: pd.DataFrame, products: pd.DataFrame, inter: pd.DataFrame) -> None:
    """Drop/create tables and bulk insert the dataset."""
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    users.to_sql("users", engine, if_exists="append", index=False)
    products.to_sql("products", engine, if_exists="append", index=False)
    inter.to_sql("interactions", engine, if_exists="append", index=False)


def fit_models(products: pd.DataFrame, inter: pd.DataFrame, now: pd.Timestamp, user_ids=None):
    """Fit CF and CBF; returns (cf, cbf, user-item matrix)."""
    item_index = {int(i): n for n, i in enumerate(products["id"])}
    ids = sorted(user_ids if user_ids is not None else inter["user_id"].unique())
    matrix = build_matrix(inter, {int(u): n for n, u in enumerate(ids)}, item_index, now)
    return CollaborativeFilter().fit(matrix), ContentBasedFilter().fit(products), matrix


def _rank_metrics(recs: list[int], rel: set[int], k: int) -> tuple[float, float, float]:
    hits = [1.0 if r in rel else 0.0 for r in recs[:k]]
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(rel), k)))
    return sum(hits) / k, sum(hits) / len(rel), dcg / idcg if idcg else 0.0


def evaluate(products: pd.DataFrame, inter: pd.DataFrame, k: int = TOP_K, max_users: int = 250,
             seed: int = SEED) -> dict:
    """Temporal split (80% time quantile): train on past, test on future cart/purchase events."""
    cutoff = inter["timestamp"].quantile(0.8)
    train, test = inter[inter["timestamp"] <= cutoff], inter[inter["timestamp"] > cutoff]
    cf, cbf, _ = fit_models(products, train, cutoff)
    rec = HybridRecommender(cf, cbf, products, train)
    bought = train[train["event_type"] == "purchase"].groupby("user_id")["product_id"].agg(set)
    fut = test[test["event_type"].isin(["cart", "purchase"])].groupby("user_id")["product_id"].agg(set)
    users = [u for u in fut.index if u in set(train["user_id"])]
    users = [u for u in users if fut[u] - bought.get(u, set())]
    rng = np.random.default_rng(seed)
    if len(users) > max_users:
        users = list(rng.choice(users, max_users, replace=False))
    result = {}
    for strat in ("popular", "cf", "cbf", "hybrid"):
        agg, seen = np.zeros(3), set()
        for u in users:
            rel = fut[u] - bought.get(u, set())
            items = [i["product_id"] for i in rec.recommend(int(u), k, strat, now=cutoff)["items"]]
            agg += _rank_metrics(items, rel, k)
            seen.update(items)
        agg /= max(len(users), 1)
        result[strat] = dict(precision_at_10=round(float(agg[0]), 4), recall_at_10=round(float(agg[1]), 4),
                             ndcg_at_10=round(float(agg[2]), 4), coverage=round(len(seen) / len(products), 4))
    return dict(k=k, n_eval_users=len(users), n_train_events=len(train), n_test_events=len(test),
                split_cutoff=cutoff.isoformat(), models=result)


def train_all(seed: int = SEED, n_users: int = N_USERS, n_products: int = N_PRODUCTS, verbose: bool = True) -> dict:
    """End-to-end pipeline: generate -> seed -> evaluate -> final fit -> serialize."""
    users, products, inter = generate_dataset(n_users, n_products, seed)
    seed_database(users, products, inter)
    metrics = evaluate(products, inter, seed=seed)
    cf, cbf, matrix = fit_models(products, inter, utc_now())
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump({"cf": cf, "cbf": cbf}, MODEL_PATH)
    sparse.save_npz(MATRIX_PATH, matrix)
    metrics["generated_at"] = utc_now().isoformat()
    metrics.update(n_users=len(users), n_products=len(products), n_events=len(inter))
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    if verbose:
        print(json.dumps(metrics, indent=2))
    return metrics


def load_recommender() -> HybridRecommender:
    """Load DB + serialized models (training first if anything is missing)."""
    if not (DB_PATH.exists() and MODEL_PATH.exists() and METRICS_PATH.exists()):
        train_all(verbose=False)
    products = pd.read_sql("SELECT * FROM products ORDER BY id", engine)
    inter = pd.read_sql("SELECT user_id, product_id, event_type, timestamp FROM interactions", engine,
                        parse_dates=["timestamp"])
    m = joblib.load(MODEL_PATH)
    return HybridRecommender(m["cf"], m["cbf"], products, inter)


if __name__ == "__main__":
    train_all()
