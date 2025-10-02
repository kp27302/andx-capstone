"""
Configuration file for Trading Agent
"""

import os
from typing import Dict, Any

# Model paths
DEEPSEEK_MODEL_PATH = "/home/ubuntu/andx-capstone/models/DeepSeek-R1-Distill-Llama-8B"

# External service URLs
MARKET_AGENT_URL = os.getenv("MARKET_AGENT_URL", "http://localhost:8000")
NEWS_AGENT_URL = os.getenv("NEWS_AGENT_URL", "http://localhost:8001")

# Database configuration
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "127.0.0.1"),
    "database": os.getenv("DB_NAME", "andx"),
    "user": os.getenv("DB_USER", "kartik"),
    "password": os.getenv("DB_PASSWORD", "test"),
    "port": int(os.getenv("DB_PORT", "5433"))
}

# Trading parameters
TRADING_PARAMS = {
    "min_confidence": int(os.getenv("MIN_CONFIDENCE", "60")),
    "max_risk_tolerance": os.getenv("MAX_RISK_TOLERANCE", "medium"),
    "position_size_multiplier": {
        "high": float(os.getenv("HIGH_CONFIDENCE_SIZE", "0.1")),
        "medium": float(os.getenv("MEDIUM_CONFIDENCE_SIZE", "0.05")),
        "low": float(os.getenv("LOW_CONFIDENCE_SIZE", "0.02"))
    },
    "supported_coins": [
        "BTC", "ETH", "SOL", "ADA", "DOGE", "DOT", 
        "MATIC", "AVAX", "LINK", "UNI", "ATOM"
    ],
    "max_position_size": float(os.getenv("MAX_POSITION_SIZE", "0.2")),
    "stop_loss_pct": float(os.getenv("STOP_LOSS_PCT", "0.05")),
    "take_profit_pct": float(os.getenv("TAKE_PROFIT_PCT", "0.15"))
}

# Risk management
RISK_MANAGEMENT = {
    "max_daily_trades": int(os.getenv("MAX_DAILY_TRADES", "10")),
    "max_portfolio_risk": float(os.getenv("MAX_PORTFOLIO_RISK", "0.3")),
    "correlation_threshold": float(os.getenv("CORRELATION_THRESHOLD", "0.7")),
    "volatility_threshold": float(os.getenv("VOLATILITY_THRESHOLD", "0.1"))
}

# API configuration
API_CONFIG = {
    "host": os.getenv("API_HOST", "0.0.0.0"),
    "port": int(os.getenv("API_PORT", "8002")),
    "debug": os.getenv("DEBUG", "false").lower() == "true",
    "log_level": os.getenv("LOG_LEVEL", "info")
}

# Cache settings
CACHE_CONFIG = {
    "market_data_ttl": int(os.getenv("MARKET_DATA_TTL", "300")),  # 5 minutes
    "news_data_ttl": int(os.getenv("NEWS_DATA_TTL", "600")),     # 10 minutes
    "decision_cache_ttl": int(os.getenv("DECISION_CACHE_TTL", "1800"))  # 30 minutes
}

# Model settings
MODEL_CONFIG = {
    "max_tokens": int(os.getenv("MAX_TOKENS", "500")),
    "temperature": float(os.getenv("TEMPERATURE", "0.7")),
    "top_p": float(os.getenv("TOP_P", "0.9")),
    "use_8bit": os.getenv("USE_8BIT", "true").lower() == "true",
    "device_map": os.getenv("DEVICE_MAP", "auto")
}

def get_config() -> Dict[str, Any]:
    """Get complete configuration"""
    return {
        "deepseek_model_path": DEEPSEEK_MODEL_PATH,
        "market_agent_url": MARKET_AGENT_URL,
        "news_agent_url": NEWS_AGENT_URL,
        "db_config": DB_CONFIG,
        "trading_params": TRADING_PARAMS,
        "risk_management": RISK_MANAGEMENT,
        "api_config": API_CONFIG,
        "cache_config": CACHE_CONFIG,
        "model_config": MODEL_CONFIG
    }
