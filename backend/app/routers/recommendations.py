"""Personalized recommendations, similar items and catalog search."""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Product, User
from app.schemas import ProductOut, RecommendationResponse, SimilarItem

router = APIRouter(prefix="/api/v1", tags=["recommendations"])


@router.get("/recommendations/{user_id}", response_model=RecommendationResponse)
def recommend(user_id: int, request: Request, k: int = Query(10, ge=1, le=30),
              strategy: Literal["hybrid", "cf", "cbf", "popular"] = "hybrid",
              db: Session = Depends(get_db)) -> dict:
    """Top-k hybrid recommendations with explanations (popularity for cold-start users)."""
    if db.get(User, user_id) is None:
        raise HTTPException(404, "User not found")
    return request.app.state.rec.recommend(user_id, k, strategy)


@router.get("/items/{item_id}/similar", response_model=list[SimilarItem])
def similar(item_id: int, request: Request, k: int = Query(8, ge=1, le=30)) -> list[dict]:
    """Items most similar to the given item."""
    try:
        return request.app.state.rec.similar_items(item_id, k)
    except KeyError:
        raise HTTPException(404, "Item not found")


@router.get("/products", response_model=list[ProductOut])
def products(search: str | None = None, category: str | None = None, limit: int = Query(24, ge=1, le=100),
             db: Session = Depends(get_db)) -> list[ProductOut]:
    """Catalog browse/search."""
    q = select(Product)
    if search:
        q = q.where(Product.name.ilike(f"%{search}%") | Product.description.ilike(f"%{search}%"))
    if category:
        q = q.where(Product.category == category)
    return [ProductOut(product_id=p.id, name=p.name, category=p.category, brand=p.brand, price=p.price,
                       price_tier=p.price_tier) for p in db.scalars(q.order_by(Product.id).limit(limit))]
