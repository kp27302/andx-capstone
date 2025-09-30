from fastapi import FastAPI
from .routes import health, analyze

def create_app() -> FastAPI:
    app = FastAPI(title="Crypto News Analyst Agent", version="0.2.0")
    app.include_router(health.router, prefix="/v1")
    app.include_router(analyze.router, prefix="/v1")
    return app

app = create_app()
