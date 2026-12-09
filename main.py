
import os
import time
import secrets
import logging
import traceback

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
    Request,
)
from fastapi.responses import FileResponse, JSONResponse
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
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import (
    declarative_base,
    sessionmaker,
    relationship,
    Session,
)


# =========================================================
# 1. LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("gemini-replay")


# =========================================================
# 2. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# Make sure the static directory exists before mounting it.
STATIC_DIR.mkdir(parents=True, exist_ok=True)

APP_ACCESS_PASSWORD = os.getenv("APP_ACCESS_PASSWORD", "")
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")

ACCESS_TOKEN_EXPIRE_MINUTES = int(
    os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "120")
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./app.db",
)

# Set DEBUG_ERRORS=true temporarily if you need error details
# in API responses while debugging your personal application.
DEBUG_ERRORS = (
    os.getenv("DEBUG_ERRORS", "false").lower() == "true"
)

if not APP_ACCESS_PASSWORD:
    raise RuntimeError(
        "APP_ACCESS_PASSWORD is not configured."
    )

if len(JWT_SECRET_KEY) < 32:
    raise RuntimeError(
        "JWT_SECRET_KEY must contain at least 32 characters."
    )

if ACCESS_TOKEN_EXPIRE_MINUTES <= 0:
    raise RuntimeError(
        "ACCESS_TOKEN_EXPIRE_MINUTES must be greater than zero."
    )

# Normalize Render PostgreSQL URLs for psycopg 3.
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
# 3. DATABASE CONFIGURATION
# =========================================================

connect_args = {}

if DATABASE_URL.startswith("sqlite"):
    connect_args = {
        "check_same_thread": False,
    }

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
    pool_recycle=1800,
)

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)

Base = declarative_base()


def utc_now():
    """Return the current UTC time."""
    return datetime.now(timezone.utc)


def normalize_datetime(value):
    """Make a datetime timezone-aware in UTC."""
    if value is None:
        return None

    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


def get_db():
    """Create and close one database session per request."""
    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()


def commit_or_rollback(db: Session):
    """Commit a transaction or rollback before re-raising."""
    try:
        db.commit()

    except Exception:
        db.rollback()
        raise


# =========================================================
# 4. DATABASE MODELS
# =========================================================

class Conversation(Base):
    __tablename__ = "replay_conversations"

    id = Column(
        Integer,
        primary_key=True,
        index=True,
    )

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
    __tablename__ = "replay_messages"

    id = Column(
        Integer,
        primary_key=True,
        index=True,
    )

    conversation_id = Column(
        Integer,
        ForeignKey("replay_conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    role = Column(
        String(20),
        nullable=False,
    )

    content = Column(
        Text,
        nullable=False,
    )

    model = Column(
        String(100),
        nullable=True,
    )

    status = Column(
        String(30),
        default="success",
        nullable=False,
    )

    error_message = Column(
        Text,
        nullable=True,
    )

    created_at = Column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
        index=True,
    )

    latency_ms = Column(
        Integer,
        nullable=True,
    )

    conversation = relationship(
        "Conversation",
        back_populates="messages",
    )


Index(
    "idx_replay_messages_conversation_created",
    Message.conversation_id,
    Message.created_at,
    Message.id,
)


# =========================================================
# 5. FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Gemini Response Replay API",
    description=(
        "Personal Gemini AI application with "
        "JWT authentication, conversation history, "
        "response logging and chronological replay."
    ),
    version="3.0.0",
)

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static",
)

security = HTTPBearer(auto_error=False)


@app.on_event("startup")
def initialize_database():
    """
    Create database tables when the application starts.

    If the database is unavailable, log the full error.
    The application can still start, allowing /api/health
    to report the database problem.
    """
    try:
        Base.metadata.create_all(bind=engine)

        logger.info("Database tables initialized successfully.")

    except Exception:
        logger.exception(
            "DATABASE INITIALIZATION FAILED"
        )


# =========================================================
# 6. GLOBAL ERROR HANDLERS
# =========================================================

@app.exception_handler(SQLAlchemyError)
async def database_exception_handler(
    request: Request,
    exc: SQLAlchemyError,
):
    logger.error(
        "DATABASE ERROR | %s %s\n%s",
        request.method,
        request.url.path,
        traceback.format_exc(),
    )

    response = {
        "success": False,
        "error": "Database operation failed.",
        "path": request.url.path,
    }

    if DEBUG_ERRORS:
        response["detail"] = str(exc)

    return JSONResponse(
        status_code=503,
        content=response,
    )


@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception,
):
    logger.error(
        "UNHANDLED ERROR | %s %s\n%s",
        request.method,
        request.url.path,
        traceback.format_exc(),
    )

    response = {
        "success": False,
        "error": "Internal server error.",
        "path": request.url.path,
    }

    if DEBUG_ERRORS:
        response["detail"] = str(exc)

    return JSONResponse(
        status_code=500,
        content=response,
    )


# =========================================================
# 7. REQUEST SCHEMAS
# =========================================================

class LoginRequest(BaseModel):
    password: str = Field(
        min_length=1,
        max_length=512,
    )


class ChatRequest(BaseModel):
    prompt: str = Field(
        min_length=1,
        max_length=20000,
    )

    conversation_id: Optional[int] = None


class ConversationCreate(BaseModel):
    title: str = Field(
        default="New Conversation",
        max_length=250,
    )


# =========================================================
# 8. JWT AUTHENTICATION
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

    return jwt.encode(
        payload,
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(
        security
    ),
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
# 9. AUTHENTICATION ENDPOINTS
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

    logger.info("Successful application login.")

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
# 10. GEMINI CONFIGURATION
# =========================================================

def generate_gemini_response(prompt: str):
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured."
        )

    genai.configure(
        api_key=GEMINI_API_KEY
    )

    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
    )

    response = model.generate_content(prompt)

    response_text = getattr(
        response,
        "text",
        None,
    )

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
        genai.configure(
            api_key=GEMINI_API_KEY
        )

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
        logger.exception(
            "Unable to retrieve Gemini models."
        )

        raise HTTPException(
            status_code=502,
            detail="Unable to retrieve Gemini models.",
        )


# =========================================================
# 11. CONVERSATION MANAGEMENT
# =========================================================

@app.post("/api/conversations")
def create_conversation(
    data: ConversationCreate,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):
    logger.info(
        "CREATE CONVERSATION REQUEST | title=%s",
        data.title,
    )

    try:
        conversation = Conversation(
            title=data.title.strip() or "New Conversation",
        )

        db.add(conversation)
        commit_or_rollback(db)
        db.refresh(conversation)

        logger.info(
            "CONVERSATION CREATED | id=%s",
            conversation.id,
        )

        return {
            "id": conversation.id,
            "title": conversation.title,
            "created_at": conversation.created_at,
        }

    except Exception:
        db.rollback()

        logger.exception(
            "FAILED TO CREATE CONVERSATION"
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "Could not create conversation. "
                "Check the server logs and database connection."
            ),
        )


@app.get("/api/conversations")
def list_conversations(
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):
    try:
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

    except Exception:
        db.rollback()

        logger.exception(
            "FAILED TO LIST CONVERSATIONS"
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to load conversations.",
        )


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: int,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):
    try:
        conversation = (
            db.query(Conversation)
            .filter(Conversation.id == conversation_id)
            .first()
        )

        if not conversation:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        db.delete(conversation)
        commit_or_rollback(db)

        return {
            "success": True,
            "message": "Conversation deleted.",
        }

    except HTTPException:
        raise

    except Exception:
        db.rollback()

        logger.exception(
            "FAILED TO DELETE CONVERSATION | id=%s",
            conversation_id,
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to delete conversation.",
        )


# =========================================================
# 12. CHAT AND RESPONSE LOGGING
# =========================================================

@app.post("/api/chat")
def chat(
    data: ChatRequest,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):
    logger.info(
        "CHAT REQUEST | conversation_id=%s",
        data.conversation_id,
    )

    # -----------------------------------------------------
    # Find or create a conversation
    # -----------------------------------------------------

    try:
        if data.conversation_id is not None:
            conversation = (
                db.query(Conversation)
                .filter(
                    Conversation.id == data.conversation_id
                )
                .first()
            )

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
            commit_or_rollback(db)
            db.refresh(conversation)

        conversation_id = conversation.id

        # -------------------------------------------------
        # Save the user's prompt
        # -------------------------------------------------

        user_message = Message(
            conversation_id=conversation_id,
            role="user",
            content=data.prompt,
            status="success",
            model=GEMINI_MODEL,
            created_at=utc_now(),
        )

        db.add(user_message)
        commit_or_rollback(db)
        db.refresh(user_message)

        # -------------------------------------------------
        # Load previous successful messages
        # -------------------------------------------------

        previous_messages = (
            db.query(Message)
            .filter(
                Message.conversation_id == conversation_id,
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

    except HTTPException:
        raise

    except Exception:
        db.rollback()

        logger.exception(
            "FAILED TO PREPARE CHAT REQUEST"
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to prepare the chat request.",
        )

    # -----------------------------------------------------
    # Build Gemini prompt
    # -----------------------------------------------------

    full_prompt = (
        "You are a helpful AI assistant. "
        "Continue the conversation naturally.\n\n"
        f"{context}\n\n"
        f"USER: {data.prompt}\n\n"
        "ASSISTANT:"
    )

    # -----------------------------------------------------
    # Generate and save Gemini response
    # -----------------------------------------------------

    start_time = time.perf_counter()
    request_time = utc_now()

    try:
        answer = generate_gemini_response(
            full_prompt
        )

        latency = int(
            (time.perf_counter() - start_time) * 1000
        )

        response_time = utc_now()

        assistant_message = Message(
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
            model=GEMINI_MODEL,
            status="success",
            created_at=response_time,
            latency_ms=latency,
        )

        db.add(assistant_message)

        conversation = db.query(Conversation).filter(
            Conversation.id == conversation_id
        ).first()

        if conversation:
            conversation.updated_at = response_time

        commit_or_rollback(db)
        db.refresh(assistant_message)

        logger.info(
            "GEMINI RESPONSE SAVED | conversation_id=%s | "
            "message_id=%s | latency_ms=%s",
            conversation_id,
            assistant_message.id,
            latency,
        )

        return {
            "success": True,
            "conversation_id": conversation_id,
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

        # Roll back before attempting to save the failed request.
        db.rollback()

        logger.exception(
            "GEMINI REQUEST FAILED | conversation_id=%s",
            conversation_id,
        )

        try:
            failed_message = Message(
                conversation_id=conversation_id,
                role="assistant",
                content="",
                model=GEMINI_MODEL,
                status="failed",
                error_message=error_message,
                latency_ms=latency,
                created_at=utc_now(),
            )

            db.add(failed_message)
            commit_or_rollback(db)

        except Exception:
            db.rollback()

            logger.exception(
                "FAILED TO SAVE GEMINI ERROR TO DATABASE"
            )

        raise HTTPException(
            status_code=502,
            detail={
                "message": "Gemini request failed.",
                "error": error_message,
                "conversation_id": conversation_id,
            },
        )


# =========================================================
# 13. MESSAGE HISTORY
# =========================================================

@app.get("/api/conversations/{conversation_id}/messages")
def get_messages(
    conversation_id: int,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):
    try:
        conversation = (
            db.query(Conversation)
            .filter(Conversation.id == conversation_id)
            .first()
        )

        if not conversation:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        messages = (
            db.query(Message)
            .filter(
                Message.conversation_id == conversation_id
            )
            .order_by(
                Message.created_at.asc(),
                Message.id.asc(),
            )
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

    except HTTPException:
        raise

    except Exception:
        db.rollback()

        logger.exception(
            "FAILED TO LOAD MESSAGES | conversation_id=%s",
            conversation_id,
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to load conversation messages.",
        )


@app.get("/api/history")
def search_history(
    start_date: Optional[datetime] = Query(None),
    end_date: Optional[datetime] = Query(None),
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):
    try:
        query = db.query(Message)

        if start_date:
            query = query.filter(
                Message.created_at >= normalize_datetime(start_date)
            )

        if end_date:
            query = query.filter(
                Message.created_at <= normalize_datetime(end_date)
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

    except Exception:
        db.rollback()

        logger.exception(
            "FAILED TO SEARCH MESSAGE HISTORY"
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to search message history.",
        )


# =========================================================
# 14. CHRONOLOGICAL RESPONSE REPLAY
# =========================================================

@app.get("/api/replay/{conversation_id}")
def prepare_replay(
    conversation_id: int,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):
    try:
        conversation = (
            db.query(Conversation)
            .filter(Conversation.id == conversation_id)
            .first()
        )

        if not conversation:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        messages = (
            db.query(Message)
            .filter(
                Message.conversation_id == conversation_id
            )
            .order_by(
                Message.created_at.asc(),
                Message.id.asc(),
            )
            .all()
        )

        replay_messages = []
        previous_time = None

        for message in messages:
            current_time = normalize_datetime(
                message.created_at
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

    except HTTPException:
        raise

    except Exception:
        db.rollback()

        logger.exception(
            "FAILED TO PREPARE REPLAY | conversation_id=%s",
            conversation_id,
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to prepare conversation replay.",
        )


# =========================================================
# 15. DASHBOARD STATISTICS
# =========================================================

@app.get("/api/stats")
def dashboard_stats(
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):
    try:
        total_conversations = (
            db.query(Conversation).count()
        )

        total_messages = (
            db.query(Message).count()
        )

        successful_responses = (
            db.query(Message)
            .filter(
                Message.role == "assistant",
                Message.status == "success",
            )
            .count()
        )

        failed_responses = (
            db.query(Message)
            .filter(
                Message.role == "assistant",
                Message.status == "failed",
            )
            .count()
        )

        latency_rows = (
            db.query(Message.latency_ms)
            .filter(
                Message.role == "assistant",
                Message.status == "success",
                Message.latency_ms.isnot(None),
            )
            .all()
        )

        latency_values = [
            row[0] for row in latency_rows
        ]

        average_latency = (
            round(
                sum(latency_values) / len(latency_values),
                2,
            )
            if latency_values
            else 0
        )

        return {
            "total_conversations": total_conversations,
            "total_messages": total_messages,
            "successful_responses": successful_responses,
            "failed_responses": failed_responses,
            "average_response_latency_ms": average_latency,
        }

    except Exception:
        db.rollback()

        logger.exception(
            "FAILED TO LOAD DASHBOARD STATISTICS"
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to load dashboard statistics.",
        )


# =========================================================
# 16. HEALTH CHECK
# =========================================================

@app.get("/api/health")
def health_check():
    database_status = "connected"

    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("SELECT 1")

    except Exception:
        database_status = "unavailable"

        logger.exception(
            "HEALTH CHECK: DATABASE CONNECTION FAILED"
        )

    return {
        "status": "running",
        "database": database_status,
        "gemini_model": GEMINI_MODEL,
        "timestamp": utc_now(),
    }


# =========================================================
# 17. FRONTEND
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
