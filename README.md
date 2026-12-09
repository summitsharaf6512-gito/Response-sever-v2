
# Gemini Response Replay

A personal Gemini AI application with password-based access, JWT authentication, PostgreSQL storage, chat history, and chronological response replay.

## Features

- Application password login
- JWT authentication
- Gemini AI integration
- Conversation management
- Persistent PostgreSQL storage
- Prompt and response logging
- Response latency tracking
- Failed request logging
- Conversation history
- Chronological response replay
- Replay speed controls
- Dashboard statistics
- Gemini model discovery

## Local Setup

### 1. Clone the repository

git clone YOUR_REPOSITORY_URL
cd gemini-response-replay

### 2. Create a virtual environment

python -m venv venv

Activate it:

Windows:
venv\Scripts\activate

Linux/macOS:
source venv/bin/activate

### 3. Install dependencies

pip install -r requirements.txt

### 4. Configure environment variables

Copy .env.example to .env.

Set:

APP_ACCESS_PASSWORD
JWT_SECRET_KEY
GEMINI_API_KEY
GEMINI_MODEL
DATABASE_URL

Generate a JWT secret using:

python -c "import secrets; print(secrets.token_urlsafe(48))"

For local development, SQLite is configured by default.

### 5. Start the server

uvicorn main:app --reload

Open:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

## Render Deployment

1. Push the project to GitHub.
2. Create a new Render Blueprint using render.yaml.
3. Configure APP_ACCESS_PASSWORD.
4. Configure JWT_SECRET_KEY with your own generated secret.
5. Configure GEMINI_API_KEY.
6. Confirm the PostgreSQL database is connected.
7. Deploy the application.

## Gemini Model Selection

The default model is configured through GEMINI_MODEL.

If the configured model is unavailable, authenticate in the application and visit:

/api/models

This endpoint lists models available to your API key that support generateContent.

Choose an available model and update GEMINI_MODEL in Render.

## Replay Behaviour

Replay retrieves stored messages in chronological order.

It does not call Gemini again.

The original time gaps between messages are used as the basis for replay timing. Playback speed changes the delay between messages.

## Important Security Notes

- Never commit .env to GitHub.
- Keep APP_ACCESS_PASSWORD private.
- Keep JWT_SECRET_KEY private and separate from the application password.
- Use HTTPS in production.
- Change JWT_SECRET_KEY if it is compromised.
- JWT tokens expire according to ACCESS_TOKEN_EXPIRE_MINUTES.
- This version uses one shared application password, not individual user accounts.

## Database Notes

Tables are created automatically on first startup.

SQLAlchemy create_all does not modify existing tables when the schema changes. Use a database migration tool such as Alembic when changing an existing production database.
