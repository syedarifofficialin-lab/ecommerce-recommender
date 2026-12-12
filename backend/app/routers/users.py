"""User listing and purchase/browsing history analysis."""
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User
from app.schemas import HistoryAnalysis, UserSummary
from ml.history_analyzer import analyze_user, utc_now

router = APIRouter(prefix="/api/v1/users", tags=["users"])


@router.get("", response_model=list[UserSummary])
def list_users(request: Request, search: str | None = None, limit: int = Query(50, ge=1, le=500),
               db: Session = Depends(get_db)) -> list[UserSummary]:
    """List users with interaction counts (optionally filtered by name/segment)."""
    q = select(User)
    if search:
        q = q.where(User.name.ilike(f"%{search}%") | User.segment.ilike(f"%{search}%"))
    counts = request.app.state.rec.interactions.groupby("user_id").size()
    return [UserSummary(id=u.id, name=u.name, segment=u.segment, n_events=int(counts.get(u.id, 0)))
            for u in db.scalars(q.order_by(User.id).limit(limit))]


@router.get("/{user_id}/history-analysis", response_model=HistoryAnalysis)
def history_analysis(user_id: int, request: Request, db: Session = Depends(get_db)) -> HistoryAnalysis:
    """Weighted, time-decayed behavior summary for one user."""
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(404, "User not found")
    rec = request.app.state.rec
    stats = analyze_user(rec.user_events(user_id), rec.products, utc_now())
    return HistoryAnalysis(user_id=user.id, name=user.name, segment=user.segment, **stats)
