import os
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import DateTime, Integer, String, Text, create_engine, select, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from google import genai


APP_NAME = "Gemini Response Recorder & Replay"
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./local.db")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg://", 1)
elif DATABASE_URL.startswith("postgresql://") and "+psycopg" not in DATABASE_URL:
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, pool_pre_ping=True, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


class Interaction(Base):
    __tablename__ = "interactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    request_id: Mapped[str] = mapped_column(String(36), unique=True, index=True)
    prompt: Mapped[str] = mapped_column(Text)
    response: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    model: Mapped[str] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(30), default="processing")
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    responded_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)


Base.metadata.create_all(bind=engine)

app = FastAPI(title=APP_NAME, version="1.0.0", description="Generate, persist, search and replay Gemini responses.")
app.mount("/static", StaticFiles(directory="static"), name="static")


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20000)


def utc_now():
    return datetime.now(timezone.utc)


def serialize(row: Interaction):
    return {
        "id": row.id,
        "request_id": row.request_id,
        "prompt": row.prompt,
        "response": row.response,
        "model": row.model,
        "status": row.status,
        "error_message": row.error_message,
        "requested_at": row.requested_at.isoformat() if row.requested_at else None,
        "responded_at": row.responded_at.isoformat() if row.responded_at else None,
        "latency_ms": row.latency_ms,
    }


def get_model():
    return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    try:
        with engine.connect() as conn:
            conn.execute(select(1))
        return {"status": "ok", "database": "connected", "model": get_model()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {str(exc)}")


@app.post("/api/chat")
def chat(payload: ChatRequest):
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="Set GEMINI_API_KEY in the environment.")

    request_id = str(uuid.uuid4())
    requested_at = utc_now()
    model = get_model()
    started = time.perf_counter()

    with SessionLocal() as db:
        row = Interaction(
            request_id=request_id,
            prompt=payload.prompt,
            model=model,
            status="processing",
            requested_at=requested_at,
        )
        db.add(row)
        db.commit()
        db.refresh(row)

        try:
            client = genai.Client(api_key=api_key)
            result = client.models.generate_content(model=model, contents=payload.prompt)
            answer = result.text or ""
            responded_at = utc_now()
            row.response = answer
            row.status = "completed"
            row.responded_at = responded_at
            row.latency_ms = int((time.perf_counter() - started) * 1000)
            db.commit()
            db.refresh(row)
            return serialize(row)
        except Exception as exc:
            row.status = "failed"
            row.error_message = str(exc)[:4000]
            row.responded_at = utc_now()
            row.latency_ms = int((time.perf_counter() - started) * 1000)
            db.commit()
            raise HTTPException(status_code=502, detail=f"Gemini request failed. Recorded request_id={request_id}. Error: {str(exc)}")


@app.get("/api/history")
def history(
    from_time: Optional[datetime] = Query(default=None, alias="from"),
    to_time: Optional[datetime] = Query(default=None, alias="to"),
    limit: int = Query(default=100, ge=1, le=500),
):
    with SessionLocal() as db:
        stmt = select(Interaction)
        if from_time:
            stmt = stmt.where(Interaction.requested_at >= from_time)
        if to_time:
            stmt = stmt.where(Interaction.requested_at <= to_time)
        stmt = stmt.order_by(Interaction.requested_at.desc()).limit(limit)
        return {"items": [serialize(x) for x in db.scalars(stmt).all()], "limit": limit}


@app.get("/api/interactions/{interaction_id}")
def get_interaction(interaction_id: int):
    with SessionLocal() as db:
        row = db.get(Interaction, interaction_id)
        if not row:
            raise HTTPException(status_code=404, detail="Interaction not found")
        return serialize(row)


@app.get("/api/replay")
def replay(
    from_time: datetime = Query(alias="from"),
    to_time: datetime = Query(alias="to"),
    speed: float = Query(default=1.0, gt=0, le=100),
):
    """Return completed/failed records in original chronological order.
    replay_delay_seconds is the original gap between requests divided by speed.
    No Gemini call is made during replay.
    """
    if from_time > to_time:
        raise HTTPException(status_code=400, detail="'from' must be earlier than 'to'.")
    with SessionLocal() as db:
        stmt = (
            select(Interaction)
            .where(Interaction.requested_at >= from_time, Interaction.requested_at <= to_time)
            .order_by(Interaction.requested_at.asc(), Interaction.id.asc())
        )
        rows = db.scalars(stmt).all()

    output = []
    previous = None
    for row in rows:
        original_gap = 0.0 if previous is None else max(
            0.0, (row.requested_at - previous).total_seconds()
        )
        item = serialize(row)
        item["original_gap_seconds"] = round(original_gap, 3)
        item["replay_delay_seconds"] = round(original_gap / speed, 3)
        output.append(item)
        previous = row.requested_at

    return {
        "from": from_time.isoformat(),
        "to": to_time.isoformat(),
        "speed": speed,
        "count": len(output),
        "note": "Stored responses are replayed as-is; Gemini is not called.",
        "items": output,
    }


@app.get("/api/stats")
def stats():
    with SessionLocal() as db:
        total = db.scalar(select(func.count()).select_from(Interaction)) or 0
        completed = db.scalar(
            select(func.count()).select_from(Interaction).where(Interaction.status == "completed")
        ) or 0
        failed = db.scalar(
            select(func.count()).select_from(Interaction).where(Interaction.status == "failed")
        ) or 0
        avg_ms = db.scalar(
            select(func.avg(Interaction.latency_ms)).where(Interaction.latency_ms.is_not(None))
        )
        return {
            "total_requests": total,
            "completed": completed,
            "failed": failed,
            "average_latency_ms": round(float(avg_ms), 2) if avg_ms is not None else None,
            "model": get_model(),
        }
