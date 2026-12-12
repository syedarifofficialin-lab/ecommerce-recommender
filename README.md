# Hybrid E-Commerce Recommender

FastAPI + SQLite + scikit-learn. Collaborative filtering (TruncatedSVD), content-based filtering (TF-IDF 1-2 grams + Gaussian price affinity), dynamic alpha blending (`α = min(0.7, n/(n+12))`), MMR diversity re-ranking, explanations, cold-start popularity fallback, and live event ingestion (profiles update instantly without retraining).

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd backend
python -m ml.train_and_evaluate        # generate data, seed DB, evaluate, serialize artifacts
pytest                                 # tests
uvicorn app.main:app --reload          # open http://127.0.0.1:8000
```
(The server auto-trains on first start if artifacts are missing.) API docs: `/docs`.

## Endpoints
`GET /api/v1/users`, `/users/{id}/history-analysis`, `/recommendations/{id}?strategy=hybrid|cf|cbf|popular`, `/items/{id}/similar`, `/products`, `/metrics`, `POST /events`.

Evaluation uses a temporal split (train on first 80% of time, test on future cart/purchase events).
