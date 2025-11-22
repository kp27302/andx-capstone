"""Settings and paths configuration for GRU models"""
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = DATA_DIR / "models"
FEATURES_DIR = DATA_DIR / "features"
RAW_DATA_DIR = DATA_DIR / "raw"

# GRU Model paths
GRU_MODEL_DIR = MODELS_DIR / "gru"
GRU_MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Default model paths (will be set dynamically based on symbol)
GRU_MODEL_PATH = GRU_MODEL_DIR / "gru_best_model_BTC.pth"
GRU_SCALER_PATH = GRU_MODEL_DIR / "gru_scalers_BTC.pkl"

# Data paths
MARKET_DATA_DIR = RAW_DATA_DIR / "market"
ONCHAIN_DATA_DIR = RAW_DATA_DIR / "onchain"
NEWS_DATA_DIR = RAW_DATA_DIR / "news"

# Ensure directories exist
for dir_path in [MODELS_DIR, FEATURES_DIR, RAW_DATA_DIR, MARKET_DATA_DIR, ONCHAIN_DATA_DIR, NEWS_DATA_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

def get_model_path(symbol: str) -> Path:
    """Get model path for a specific symbol"""
    model_files = list(GRU_MODEL_DIR.glob(f"gru_best_model_{symbol}_*.pth"))
    if model_files:
        return max(model_files, key=lambda p: p.stat().st_mtime)
    return GRU_MODEL_DIR / f"gru_best_model_{symbol}.pth"

def get_scaler_path(symbol: str) -> Path:
    """Get scaler path for a specific symbol"""
    return GRU_MODEL_DIR / f"gru_scalers_{symbol}.pkl"

