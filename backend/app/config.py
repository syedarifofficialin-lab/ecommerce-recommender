"""Central configuration: paths, hyperparameters, blending and decay constants."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BASE_DIR.parent
DB_PATH = BASE_DIR / "ecommerce.db"
DATABASE_URL = f"sqlite:///{DB_PATH}"
ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "models.joblib"
MATRIX_PATH = ARTIFACT_DIR / "user_item_matrix.npz"
METRICS_PATH = ARTIFACT_DIR / "eval_metrics.json"
FRONTEND_DIR = PROJECT_DIR / "frontend"

SEED = 42
N_USERS = 300
N_PRODUCTS = 400
COLD_USERS = 5

EVENT_WEIGHTS = {"view": 1.0, "cart": 3.0, "purchase": 5.0}
HALF_LIFE_DAYS = 30.0          # time-decay half-life for implicit feedback
SVD_COMPONENTS = 24
ALPHA_MAX = 0.7                # max weight of collaborative signal
ALPHA_K = 12.0                 # alpha = n/(n+K): more history -> more CF
PRICE_WEIGHT = 0.3             # share of CBF score driven by price-tier affinity
PRICE_SIGMA = 0.7              # Gaussian width in log-price space
MMR_LAMBDA = 0.75              # relevance vs diversity trade-off
CANDIDATE_POOL = 50
TOP_K = 10
