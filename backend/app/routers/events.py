"""Live event ingestion with instant profile update."""
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import InteractionLog, Product, User
from app.schemas import EventIn, EventResponse
from ml.history_analyzer import utc_now

router = APIRouter(prefix="/api/v1", tags=["events"])


@router.post("/events", response_model=EventResponse, status_code=201)
def ingest_event(ev: EventIn, request: Request, db: Session = Depends(get_db)) -> EventResponse:
    """Persist a view/cart/purchase event and update the in-memory profile immediately."""
    if db.get(User, ev.user_id) is None:
        raise HTTPException(404, "User not found")
    if db.get(Product, ev.product_id) is None:
        raise HTTPException(404, "Product not found")
    now = utc_now()
    row = InteractionLog(user_id=ev.user_id, product_id=ev.product_id, event_type=ev.event_type,
                         timestamp=now.to_pydatetime())
    db.add(row)
    db.commit()
    rec = request.app.state.rec
    rec.add_event(ev.user_id, ev.product_id, ev.event_type, now)
    out = rec.recommend(ev.user_id, 5)
    return EventResponse(status="recorded", event_id=row.id, user_id=ev.user_id, n_events=out["n_events"],
                         mode=out["mode"], top_recommendations=out["items"])
