"""Synthetic e-commerce data: users, catalog items and temporal interaction logs."""
from datetime import timedelta

import numpy as np
import pandas as pd

from app.config import COLD_USERS, N_PRODUCTS, N_USERS, SEED
from ml.history_analyzer import utc_now

CATEGORY_SPECS: dict[str, dict] = {
    "Electronics": dict(adj=["wireless", "bluetooth", "smart", "portable", "noise-cancelling", "ultra-hd"],
                        nouns=["headphones", "speaker", "camera", "smartwatch", "charger", "tablet"],
                        brands=["Voltix", "Soniq", "Nexa", "Pulse"], price=(25, 900),
                        blurb="Cutting-edge gadget with long battery life and fast connectivity."),
    "Fashion": dict(adj=["slim-fit", "cotton", "vintage", "casual", "waterproof", "classic"],
                    nouns=["jacket", "sneakers", "jeans", "hoodie", "dress", "backpack"],
                    brands=["Urbanic", "Threadly", "Nordwear", "Lumen"], price=(15, 300),
                    blurb="Comfortable everyday apparel with premium stitching and style."),
    "Home & Kitchen": dict(adj=["stainless", "non-stick", "compact", "electric", "ceramic", "programmable"],
                           nouns=["blender", "cookware set", "air fryer", "kettle", "coffee maker", "toaster"],
                           brands=["Cozera", "Hearth", "Kitchly", "Domus"], price=(20, 500),
                           blurb="Durable kitchen appliance that makes cooking at home effortless."),
    "Sports & Outdoors": dict(adj=["lightweight", "trail", "insulated", "ergonomic", "adjustable", "all-terrain"],
                              nouns=["tent", "yoga mat", "dumbbell set", "running shoes", "water bottle", "bike helmet"],
                              brands=["Summit", "Kinetix", "Trekr", "Vigor"], price=(12, 450),
                              blurb="Performance gear built for training, hiking and outdoor adventures."),
    "Beauty": dict(adj=["hydrating", "organic", "vegan", "matte", "anti-aging", "mineral"],
                   nouns=["serum", "moisturizer", "lipstick", "shampoo", "face mask", "perfume"],
                   brands=["Glowe", "Aura", "Velvette", "Pure"], price=(8, 220),
                   blurb="Skincare and beauty essential with gentle, dermatologist-tested formula."),
    "Books": dict(adj=["bestselling", "illustrated", "award-winning", "collector's", "paperback", "updated"],
                  nouns=["novel", "cookbook", "biography", "science guide", "thriller", "history"],
                  brands=["Pagewise", "Inkwell", "Quill", "Lore"], price=(6, 60),
                  blurb="Engaging read with compelling storytelling and expert insight."),
    "Toys & Games": dict(adj=["educational", "wooden", "remote-control", "multiplayer", "building", "plush"],
                         nouns=["puzzle", "board game", "robot kit", "lego-style set", "drone", "doll house"],
                         brands=["Playon", "Bricko", "Funtopia", "Whimsy"], price=(9, 250),
                         blurb="Fun toy that sparks creativity and keeps kids and families entertained."),
    "Office & Study": dict(adj=["ergonomic", "wireless", "adjustable", "minimalist", "dual", "premium"],
                           nouns=["desk chair", "notebook", "standing desk", "monitor", "keyboard", "desk lamp"],
                           brands=["Workly", "Deskio", "Paperly", "Focus"], price=(5, 800),
                           blurb="Productivity upgrade for a comfortable home office or study space."),
}
TIERS = [(50, "budget"), (200, "mid")]


def _tier(price: float) -> str:
    for limit, name in TIERS:
        if price < limit:
            return name
    return "premium"


def generate_dataset(n_users: int = N_USERS, n_products: int = N_PRODUCTS, seed: int = SEED,
                     now: pd.Timestamp | None = None, cold_users: int = COLD_USERS
                     ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (users, products, interactions) with category/price-driven behavior and timestamps."""
    rng = np.random.default_rng(seed)
    now = now if now is not None else utc_now()
    cats = list(CATEGORY_SPECS)

    prods = []
    for i in range(n_products):
        cat = cats[i % len(cats)]
        s = CATEGORY_SPECS[cat]
        noun, brand = str(rng.choice(s["nouns"])), str(rng.choice(s["brands"]))
        a1, a2 = (str(x) for x in rng.choice(s["adj"], 2, replace=False))
        lo, hi = s["price"]
        price = round(float(np.exp(rng.uniform(np.log(lo), np.log(hi)))), 2)
        prods.append(dict(id=i + 1, name=f"{brand} {a1.title()} {noun.title()} {int(rng.integers(10, 99))}",
                          category=cat, brand=brand, price=price, price_tier=_tier(price),
                          description=f"{a1} {a2} {noun} from {brand}. {s['blurb']}"))
    products = pd.DataFrame(prods)
    popularity = rng.pareto(1.5, n_products) + 1.0
    by_cat = {}
    for c in cats:
        idx = np.where(products["category"].to_numpy() == c)[0]
        order = np.argsort(np.argsort(np.log(products["price"].to_numpy()[idx])))
        by_cat[c] = (idx, order / max(len(idx) - 1, 1))

    users, rows = [], []
    for u in range(1, n_users + 1):
        prefs = [str(c) for c in rng.choice(cats, 2, replace=False)]
        price_pos = rng.uniform(0.15, 0.85)
        users.append(dict(id=u, name=f"User {u:03d}", segment=f"{prefs[0]} fan"))
        n_sessions = 0 if u > n_users - cold_users else int(rng.poisson(22)) + 6
        for _ in range(n_sessions):
            cat = prefs[int(rng.choice(2, p=[0.6, 0.4]))] if rng.random() < 0.8 else str(rng.choice(cats))
            idx, rank = by_cat[cat]
            p = popularity[idx] * np.exp(-((rank - price_pos) ** 2) / (2 * 0.25 ** 2))
            pid = int(products["id"].to_numpy()[rng.choice(idx, p=p / p.sum())])
            t = now - timedelta(days=float(rng.uniform(0, 120)))
            rows.append((u, pid, "view", t))
            if rng.random() < 0.35:
                t_cart = min(t + timedelta(minutes=float(rng.uniform(2, 60))), now)
                rows.append((u, pid, "cart", t_cart))
                if rng.random() < 0.55:
                    rows.append((u, pid, "purchase", min(t_cart + timedelta(hours=float(rng.uniform(0.2, 48))), now)))
    inter = pd.DataFrame(rows, columns=["user_id", "product_id", "event_type", "timestamp"])
    inter["timestamp"] = pd.to_datetime(inter["timestamp"])
    return pd.DataFrame(users), products, inter.sort_values("timestamp").reset_index(drop=True)
