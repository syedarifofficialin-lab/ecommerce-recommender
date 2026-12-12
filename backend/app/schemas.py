"""Pydantic v2 request/response models."""
from typing import Literal

from pydantic import BaseModel, Field


class UserSummary(BaseModel):
    id: int
    name: str
    segment: str
    n_events: int


class ProductOut(BaseModel):
    product_id: int
    name: str
    category: str
    brand: str
    price: float
    price_tier: str


class RecommendationItem(ProductOut):
    score: float
    cf_score: float
    cbf_score: float
    reasons: list[str]


class RecommendationResponse(BaseModel):
    user_id: int
    mode: str
    alpha: float
    n_events: int
    items: list[RecommendationItem]


class SimilarItem(ProductOut):
    similarity: float


class CategoryShare(BaseModel):
    category: str
    weight: float
    share: float


class BrandShare(BaseModel):
    brand: str
    weight: float


class RecentEvent(BaseModel):
    product_id: int
    name: str
    category: str
    event_type: str
    timestamp: str


class HistoryAnalysis(BaseModel):
    user_id: int
    name: str
    segment: str
    total_events: int
    event_counts: dict[str, int]
    avg_price: float
    preferred_price_tier: str | None
    top_categories: list[CategoryShare]
    top_brands: list[BrandShare]
    recent_activity: list[RecentEvent]


class EventIn(BaseModel):
    user_id: int
    product_id: int
    event_type: Literal["view", "cart", "purchase"]


class EventResponse(BaseModel):
    status: str
    event_id: int
    user_id: int
    n_events: int
    mode: str
    top_recommendations: list[RecommendationItem] = Field(default_factory=list)
