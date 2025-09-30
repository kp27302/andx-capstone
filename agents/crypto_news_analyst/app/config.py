from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # FinBERT backbone
    FINBERT_MODEL_ID: str = "/home/ubuntu/andx-capstone/models/finbert"
    FINBERT_DTYPE: str = "auto"

    # Enrichment LLMs (Transformers local)
    LLM_PRIMARY_ID: str = "/home/ubuntu/andx-capstone/models/Qwen2.5-32B-Instruct"
    LLM_SECONDARY_ID: str = "/home/ubuntu/andx-capstone/models/DeepSeek-R1-Distill-Llama-8B"
    HF_TOKEN: str | None = None
    TORCH_DTYPE: str = "bfloat16"
    DEVICE_MAP: str = "cuda:0"
    MAX_NEW_TOKENS: int = 384
    TEMPERATURE: float = 0.2
    TOP_P: float = 0.9
    USE_SECONDARY_FOR_BATCH: bool = True

    # Scoring weights
    LEXICON_WEIGHT: float = 0.7
    LLM_WEIGHT: float = 0.3
    NOVELTY_THRESHOLD: float = 0.75

    # Recency time constants (seconds)
    TAU_7D: int = 24*3600
    TAU_24H: int = 6*3600
    TAU_60M: int = 15*60
    TAU_10M: int = 3*60

    # Infra
    DATABASE_URL: str = "postgresql+psycopg://kartik:test@localhost:5432/andx"
    REDIS_URL: str = "redis://kartik:test@127.0.0.1:6379/0"
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"

settings = Settings()
