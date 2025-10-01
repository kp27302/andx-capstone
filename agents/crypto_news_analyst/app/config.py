"""
Configuration for crypto sentiment agent
"""
from pydantic_settings import BaseSettings
from typing import List

class Settings(BaseSettings):
    # Model paths (local server models)
    FINBERT_MODEL_PATH: str = "/home/ubuntu/andx-capstone/models/finbert"
    DEEPSEEK_MODEL_PATH: str = "/home/ubuntu/andx-capstone/models/DeepSeek-R1-Distill-Llama-8B"
    
    # Database settings
    DATABASE_URL: str = "postgresql+psycopg://kartik:test@127.0.0.1:5433/andx"
    REDIS_URL: str = "redis://:test@127.0.0.1:6379/0"
    
    # Analysis settings
    MAX_TEXT_LENGTH: int = 2000
    SENTIMENT_THRESHOLD: float = 0.1
    CONFIDENCE_THRESHOLD: float = 0.5
    
    # Scraping settings
    SCRAPING_INTERVAL_MINUTES: int = 30
    MAX_ARTICLES_PER_SOURCE: int = 50  # Increased from 20
    MAX_SOCIAL_POSTS: int = 100
    
    # API settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    
    # Twitter API (optional)
    TWITTER_BEARER_TOKEN: str = "AAAAAAAAAAAAAAAAAAAAACYH4gEAAAAAKFrnARjB0UZpYnuV9KtS052wn9s%3Dg17Z2xnYWcWMBuGyPs1GJ0e0G8gxb4m23Ua7s5fkoi738dtQ4y"
    
    # Social media settings
    MAX_TWITTER_POSTS: int = 50
    MAX_REDDIT_POSTS: int = 20
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    # Supported cryptocurrencies
    SUPPORTED_COINS: List[str] = [
        "bitcoin", "ethereum", "binance", "cardano", "solana",
        "polkadot", "chainlink", "litecoin", "ripple", "dogecoin"
    ]
    
    # News sources
    NEWS_SOURCES: List[str] = [
        "coindesk", "cointelegraph", "decrypt", "theblock"
    ]
    
    # Social media sources
    SOCIAL_SOURCES: List[str] = [
        "twitter"
    ]
    
    class Config:
        env_file = ".env"

settings = Settings()
