#!/usr/bin/env python3
"""
Crypto Sentiment Analysis Agent
Main entry point for the application
"""
import asyncio
import uvicorn
from loguru import logger
import sys
from pathlib import Path

# Add the app directory to Python path
sys.path.append(str(Path(__file__).parent / "app"))

from app.config import settings
from app.api import app

def setup_logging():
    """Configure logging"""
    logger.remove()  # Remove default handler
    logger.add(
        sys.stdout,
        level=settings.LOG_LEVEL,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    )
    logger.add(
        "logs/crypto_sentiment.log",
        level=settings.LOG_LEVEL,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        rotation="1 day",
        retention="30 days"
    )

def main():
    """Main application entry point"""
    # Create logs directory
    Path("logs").mkdir(exist_ok=True)
    
    # Setup logging
    setup_logging()
    
    logger.info("Starting Crypto Sentiment Analysis Agent")
    logger.info(f"FinBERT model path: {settings.FINBERT_MODEL_PATH}")
    logger.info(f"DeepSeek model path: {settings.DEEPSEEK_MODEL_PATH}")
    logger.info(f"Database URL: {settings.DATABASE_URL}")
    logger.info(f"Redis URL: {settings.REDIS_URL}")
    
    # Start the FastAPI application
    uvicorn.run(
        app,
        host=settings.API_HOST,
        port=settings.API_PORT,
        log_level=settings.LOG_LEVEL.lower(),
        access_log=True
    )

if __name__ == "__main__":
    main()
