"""Unit + integration tests for analytics, CF, CBF, hybrid ranking and API routes."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from ml.data_generator import generate_dataset
from ml.history_analyzer import analyze_user, event_weights, utc_now
from ml.hybrid_ranker import HybridRecommender
from ml.train_and_evaluate import fit_models


@pytest.fixture(scope="module")
def small():
    now = utc_now()
    users, products, inter = generate_dataset(60, 80, seed=1, now=now, cold_users=3)
    cf, cbf, matrix = fit_models(products, inter, now)
    return dict(users=users, products=products, inter=inter, cf=cf, cbf=cbf, matrix=matrix, now=now,
                rec=HybridRecommender(cf, cbf, products, inter))


def test_weights_and_time_decay():
    now = utc_now()
    df = pd.DataFrame({"event_type": ["purchase", "purchase", "view"],
                       "timestamp": [now, now - pd.Timedelta(days=30), now]})
    w = event_weights(df, now)
    assert w[0] == pytest.approx(5.0) and w[1] == pytest.approx(2.5) and w[2] == pytest.approx(1.0)


def test_history_analysis(small):
    uid = int(small["inter"]["user_id"].iloc[0])
    stats = analyze_user(small["rec"].user_events(uid), small["rec"].products, small["now"])
    assert stats["total_events"] > 0 and stats["top_categories"]
    assert sum(stats["event_counts"].values()) == stats["total_events"]
    assert analyze_user(small["inter"].iloc[0:0], small["rec"].products, small["now"])["total_events"] == 0


def test_collaborative_filter(small):
    cf, m = small["cf"], small["matrix"]
    assert cf.score(m[0]).shape == (m.shape[1],)
    assert cf.popularity_scores().shape == (m.shape[1],)


def test_content_based_similarity(small):
    s = small["cbf"].similar(0)
    assert s.argmax() == 0 and s[0] == pytest.approx(1.0)


def test_hybrid_cold_start_and_warm(small):
    rec = small["rec"]
    cold = rec.recommend(small["users"]["id"].iloc[-1], 5)
    assert cold["mode"] == "cold_start" and len(cold["items"]) == 5
    uid = int(small["inter"].loc[small["inter"]["event_type"] == "purchase", "user_id"].iloc[0])
    warm = rec.recommend(uid, 10)
    bought = set(rec.user_events(uid).query("event_type == 'purchase'")["product_id"])
    assert warm["mode"] == "hybrid" and 0 < warm["alpha"] <= 0.7
    assert not bought & {i["product_id"] for i in warm["items"]}
    assert all(i["reasons"] for i in warm["items"])


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_api_users_and_history(client):
    users = client.get("/api/v1/users?limit=5").json()
    assert len(users) == 5 and {"id", "name", "segment", "n_events"} <= users[0].keys()
    r = client.get("/api/v1/users/1/history-analysis")
    assert r.status_code == 200 and {"top_categories", "recent_activity", "event_counts"} <= r.json().keys()
    assert client.get("/api/v1/users/99999/history-analysis").status_code == 404


def test_api_recommendations_and_similar(client):
    r = client.get("/api/v1/recommendations/1?k=6")
    assert r.status_code == 200
    body = r.json()
    assert len(body["items"]) == 6 and {"score", "reasons", "price"} <= body["items"][0].keys()
    assert client.get("/api/v1/recommendations/1?strategy=bogus").status_code == 422
    assert client.get("/api/v1/recommendations/99999").status_code == 404
    s = client.get("/api/v1/items/1/similar?k=4")
    assert s.status_code == 200 and len(s.json()) == 4 and 1 not in [i["product_id"] for i in s.json()]
    assert client.get("/api/v1/items/99999/similar").status_code == 404
    assert client.get("/api/v1/products?search=headphones").status_code == 200


def test_api_events_update_profile(client):
    before = client.get("/api/v1/recommendations/2").json()["n_events"]
    r = client.post("/api/v1/events", json={"user_id": 2, "product_id": 5, "event_type": "cart"})
    assert r.status_code == 201 and r.json()["n_events"] == before + 1
    assert client.post("/api/v1/events", json={"user_id": 2, "product_id": 5, "event_type": "bad"}).status_code == 422
    assert client.post("/api/v1/events", json={"user_id": 99999, "product_id": 5, "event_type": "view"}).status_code == 404


def test_api_cold_start_user_learns(client):
    uid = client.get("/api/v1/users?limit=500").json()[-1]["id"]
    assert client.get(f"/api/v1/recommendations/{uid}").json()["mode"] in ("cold_start", "hybrid")


def test_api_metrics_and_frontend(client):
    m = client.get("/api/v1/metrics").json()
    assert {"precision_at_10", "recall_at_10", "ndcg_at_10", "coverage"} <= m["models"]["hybrid"].keys()
    assert client.get("/").status_code == 200
