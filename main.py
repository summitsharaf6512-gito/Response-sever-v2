
import os
import time
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import jwt
import google.generativeai as genai

from fastapi import (
    FastAPI,
    Depends,
    HTTPException,
    status,
    Query,
)
from fastapi.responses import FileResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel, Field

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Text,
    DateTime,
    ForeignKey,
    Index,
)
from sqlalchemy.orm import (
    declarative_base,
    sessionmaker,
    relationship,
    Session,
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

APP_ACCESS_PASSWORD = os.getenv("APP_ACCESS_PASSWORD", "")
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(
    os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "120")
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./app.db")

if not APP_ACCESS_PASSWORD:
    raise RuntimeError("APP_ACCESS_PASSWORD is not configured.")

if len(JWT_SECRET_KEY) < 32:
    raise RuntimeError(
        "JWT_SECRET_KEY must contain at least 32 characters."
    )

if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace(
        "postgres://",
        "postgresql+psycopg://",
        1,
    )
elif DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace(
        "postgresql://",
        "postgresql+psycopg://",
        1,
    )

# =========================================================
# 2. DATABASE CONFIGURATION
# =========================================================

connect_args = {}

if DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def utc_now():
    return datetime.now(timezone.utc)


# =========================================================
# 3. DATABASE MODELS
# =========================================================

class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, index=True)

    title = Column(
        String(250),
        default="New Conversation",
        nullable=False,
    )

    created_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    updated_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.id",
    )


class Message(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, index=True)

    conversation_id = Column(
        Integer,
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    role = Column(String(20), nullable=False)

    content = Column(Text, nullable=False)

    model = Column(String(100), nullable=True)

    status = Column(
        String(30),
        default="success",
        nullable=False,
    )

    error_message = Column(Text, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )

    latency_ms = Column(Integer, nullable=True)

    conversation = relationship(
        "Conversation",
        back_populates="messages",
    )


Index(
    "idx_messages_conversation_created",
    Message.conversation_id,
    Message.created_at,
    Message.id,
)

Base.metadata.create_all(bind=engine)


# =========================================================
# 4. FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Gemini Response Replay API",
    description="Personal Gemini AI application with JWT authentication and response replay.",
    version="2.0.0",
)

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static",
)

security = HTTPBearer(auto_error=False)


# =========================================================
# 5. REQUEST SCHEMAS
# =========================================================

class LoginRequest(BaseModel):
    password: str = Field(min_length=1, max_length=512)


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20000)
    conversation_id: Optional[int] = None


class ConversationCreate(BaseModel):
    title: str = Field(
        default="New Conversation",
        max_length=250,
    )


# =========================================================
# 6. JWT AUTHENTICATION
# =========================================================

def create_access_token():

    now = utc_now()

    payload = {
        "sub": "personal-app-user",
        "iat": now,
        "exp": now + timedelta(
            minutes=ACCESS_TOKEN_EXPIRE_MINUTES
        ),
    }

    token = jwt.encode(
        payload,
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )

    return token


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )

    token = credentials.credentials

    try:
        payload = jwt.decode(
            token,
            JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
            options={
                "require": ["exp", "iat", "sub"],
            },
        )

        if payload.get("sub") != "personal-app-user":
            raise HTTPException(
                status_code=401,
                detail="Invalid authentication token.",
            )

        return payload

    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=401,
            detail="Session expired. Please log in again.",
        )

    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token.",
        )


# =========================================================
# 7. PASSWORD LOGIN
# =========================================================

@app.post("/api/auth/login")
def login(data: LoginRequest):

    valid_password = secrets.compare_digest(
        data.password.encode("utf-8"),
        APP_ACCESS_PASSWORD.encode("utf-8"),
    )

    if not valid_password:
        raise HTTPException(
            status_code=401,
            detail="Incorrect password.",
        )

    token = create_access_token()

    return {
        "success": True,
        "access_token": token,
        "token_type": "bearer",
        "expires_in_minutes": ACCESS_TOKEN_EXPIRE_MINUTES,
    }


@app.get("/api/auth/me")
def verify_session(
    user=Depends(get_current_user),
):
    return {
        "authenticated": True,
        "user": user["sub"],
    }


# =========================================================
# 8. GEMINI CONFIGURATION
# =========================================================

def generate_gemini_response(prompt: str):

    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    genai.configure(api_key=GEMINI_API_KEY)

    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
    )

    response = model.generate_content(prompt)

    response_text = getattr(response, "text", None)

    if not response_text:
        raise RuntimeError(
            "Gemini returned an empty response."
        )

    return response_text


@app.get("/api/models")
def get_available_models(
    user=Depends(get_current_user),
):

    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Gemini API key is not configured.",
        )

    try:
        genai.configure(api_key=GEMINI_API_KEY)

        models = []

        for model in genai.list_models():

            methods = getattr(
                model,
                "supported_generation_methods",
                [],
            )

            if "generateContent" in methods:
                models.append({
                    "name": model.name,
                    "display_name": getattr(
                        model,
                        "display_name",
                        model.name,
                    ),
                })

        return {
            "configured_model": GEMINI_MODEL,
            "available_models": models,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Unable to retrieve Gemini models: {str(exc)}",
        )


# =========================================================
# 9. CONVERSATION MANAGEMENT
# =========================================================

@app.post("/api/conversations")
def create_conversation(
    data: ConversationCreate,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):

    conversation = Conversation(
        title=data.title,
    )

    db.add(conversation)
    db.commit()
    db.refresh(conversation)

    return {
        "id": conversation.id,
        "title": conversation.title,
        "created_at": conversation.created_at,
    }


@app.get("/api/conversations")
def list_conversations(
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):

    conversations = (
        db.query(Conversation)
        .order_by(Conversation.updated_at.desc())
        .all()
    )

    return [
        {
            "id": item.id,
            "title": item.title,
            "created_at": item.created_at,
            "updated_at": item.updated_at,
            "message_count": len(item.messages),
        }
        for item in conversations
    ]


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: int,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):

    conversation = db.query(Conversation).filter(
        Conversation.id == conversation_id
    ).first()

    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    db.delete(conversation)
    db.commit()

    return {
        "success": True,
        "message": "Conversation deleted.",
    }


# =========================================================
# 10. CHAT AND RESPONSE LOGGING
# =========================================================

@app.post("/api/chat")
def chat(
    data: ChatRequest,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):

    # Find or create conversation

    if data.conversation_id:

        conversation = db.query(Conversation).filter(
            Conversation.id == data.conversation_id
        ).first()

        if not conversation:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

    else:

        conversation = Conversation(
            title=data.prompt[:60],
        )

        db.add(conversation)
        db.commit()
        db.refresh(conversation)

    # Store user's prompt

    user_message = Message(
        conversation_id=conversation.id,
        role="user",
        content=data.prompt,
        status="success",
        model=GEMINI_MODEL,
    )

    db.add(user_message)
    db.commit()

    # Build context from earlier messages

    previous_messages = (
        db.query(Message)
        .filter(
            Message.conversation_id == conversation.id,
            Message.id != user_message.id,
            Message.status == "success",
        )
        .order_by(Message.id.asc())
        .limit(30)
        .all()
    )

    context_parts = []

    for message in previous_messages:
        context_parts.append(
            f"{message.role.upper()}: {message.content}"
        )

    context = "\n\n".join(context_parts)

    full_prompt = (
        "You are a helpful AI assistant. "
        "Continue the conversation naturally.\n\n"
        f"{context}\n\n"
        f"USER: {data.prompt}\n\n"
        "ASSISTANT:"
    )

    # Generate Gemini response and record its timing

    start_time = time.perf_counter()
    request_time = utc_now()

    try:

        answer = generate_gemini_response(full_prompt)

        latency = int(
            (time.perf_counter() - start_time) * 1000
        )

        response_time = utc_now()

        assistant_message = Message(
            conversation_id=conversation.id,
            role="assistant",
            content=answer,
            model=GEMINI_MODEL,
            status="success",
            created_at=response_time,
            latency_ms=latency,
        )

        db.add(assistant_message)

        conversation.updated_at = response_time

        db.commit()
        db.refresh(assistant_message)

        return {
            "success": True,
            "conversation_id": conversation.id,
            "message_id": assistant_message.id,
            "prompt": data.prompt,
            "response": answer,
            "model": GEMINI_MODEL,
            "status": "success",
            "latency_ms": latency,
            "created_at": response_time,
        }

    except Exception as exc:

        latency = int(
            (time.perf_counter() - start_time) * 1000
        )

        error_message = str(exc)

        failed_message = Message(
            conversation_id=conversation.id,
            role="assistant",
            content="",
            model=GEMINI_MODEL,
            status="failed",
            error_message=error_message,
            latency_ms=latency,
            created_at=utc_now(),
        )

        db.add(failed_message)
        db.commit()

        raise HTTPException(
            status_code=502,
            detail={
                "message": "Gemini request failed.",
                "error": error_message,
                "conversation_id": conversation.id,
            },
        )


# =========================================================
# 11. MESSAGE HISTORY
# =========================================================

@app.get("/api/conversations/{conversation_id}/messages")
def get_messages(
    conversation_id: int,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):

    conversation = db.query(Conversation).filter(
        Conversation.id == conversation_id
    ).first()

    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    messages = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc(), Message.id.asc())
        .all()
    )

    return [
        {
            "id": message.id,
            "role": message.role,
            "content": message.content,
            "model": message.model,
            "status": message.status,
            "error_message": message.error_message,
            "latency_ms": message.latency_ms,
            "created_at": message.created_at,
        }
        for message in messages
    ]


@app.get("/api/history")
def search_history(
    start_date: Optional[datetime] = Query(None),
    end_date: Optional[datetime] = Query(None),
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):

    query = db.query(Message)

    if start_date:
        query = query.filter(
            Message.created_at >= start_date
        )

    if end_date:
        query = query.filter(
            Message.created_at <= end_date
        )

    messages = (
        query.order_by(
            Message.created_at.desc(),
            Message.id.desc(),
        )
        .limit(500)
        .all()
    )

    return [
        {
            "id": item.id,
            "conversation_id": item.conversation_id,
            "role": item.role,
            "content": item.content,
            "status": item.status,
            "model": item.model,
            "latency_ms": item.latency_ms,
            "created_at": item.created_at,
        }
        for item in messages
    ]


# =========================================================
# 12. CHRONOLOGICAL REPLAY
# =========================================================

@app.get("/api/replay/{conversation_id}")
def prepare_replay(
    conversation_id: int,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):

    conversation = db.query(Conversation).filter(
        Conversation.id == conversation_id
    ).first()

    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    messages = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(
            Message.created_at.asc(),
            Message.id.asc(),
        )
        .all()
    )

    replay_messages = []

    previous_time = None

    for message in messages:

        current_time = message.created_at

        if current_time.tzinfo is None:
            current_time = current_time.replace(
                tzinfo=timezone.utc
            )

        if previous_time is None:
            gap_ms = 0
        else:
            gap_ms = max(
                0,
                int(
                    (
                        current_time - previous_time
                    ).total_seconds() * 1000
                ),
            )

        replay_messages.append({
            "id": message.id,
            "role": message.role,
            "content": message.content,
            "status": message.status,
            "error_message": message.error_message,
            "model": message.model,
            "latency_ms": message.latency_ms,
            "created_at": current_time,
            "gap_ms": gap_ms,
        })

        previous_time = current_time

    return {
        "conversation_id": conversation_id,
        "total_messages": len(replay_messages),
        "messages": replay_messages,
    }


# =========================================================
# 13. DASHBOARD STATISTICS
# =========================================================

@app.get("/api/stats")
def dashboard_stats(
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):

    total_conversations = db.query(
        Conversation
    ).count()

    total_messages = db.query(
        Message
    ).count()

    successful_responses = db.query(
        Message
    ).filter(
        Message.role == "assistant",
        Message.status == "success",
    ).count()

    failed_responses = db.query(
        Message
    ).filter(
        Message.role == "assistant",
        Message.status == "failed",
    ).count()

    average_latency = (
        db.query(Message)
        .filter(
            Message.role == "assistant",
            Message.status == "success",
            Message.latency_ms.isnot(None),
        )
        .with_entities(Message.latency_ms)
        .all()
    )

    latency_values = [
        item[0] for item in average_latency
    ]

    avg_latency = (
        round(sum(latency_values) / len(latency_values), 2)
        if latency_values
        else 0
    )

    return {
        "total_conversations": total_conversations,
        "total_messages": total_messages,
        "successful_responses": successful_responses,
        "failed_responses": failed_responses,
        "average_response_latency_ms": avg_latency,
    }


# =========================================================
# 14. HEALTH CHECK
# =========================================================

@app.get("/api/health")
def health_check():

    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("SELECT 1")

        database_status = "connected"

    except Exception:
        database_status = "unavailable"

    return {
        "status": "running",
        "database": database_status,
        "gemini_model": GEMINI_MODEL,
        "timestamp": utc_now(),
    }


# =========================================================
# 15. FRONTEND
# =========================================================

@app.get("/")
def home():

    index_file = STATIC_DIR / "index.html"

    if not index_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Frontend file not found.",
        )

    return FileResponse(index_file)
