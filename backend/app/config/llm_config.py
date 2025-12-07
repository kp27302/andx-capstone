"""LLM Configuration - Centralized configuration for local LLM models"""
import os
from dotenv import load_dotenv

load_dotenv()

class LLMConfig:
    """Configuration for LLM models"""
    
    # Enable/disable local LLM usage
    USE_LOCAL_LLM = os.getenv("USE_LOCAL_LLM", "true").lower() == "true"
    
    # Model selection
    DEFAULT_MODEL = os.getenv("LOCAL_LLM_MODEL", "llama2-7b-chat")
    
    # Model assignments by use case
    MODELS = {
        "chat": os.getenv("CHAT_MODEL", "deepseek-r1-8b"),
        "reasoning": os.getenv("REASONING_MODEL", "deepseek-r1-8b"),
        "instruction": os.getenv("INSTRUCTION_MODEL", "qwen2.5-32b"),
        "sentiment": os.getenv("SENTIMENT_MODEL", "finbert"),
        "trading": os.getenv("TRADING_MODEL", "deepseek-r1-8b"),
        "analysis": os.getenv("ANALYSIS_MODEL", "deepseek-r1-8b"),
    }
    
    # Performance settings
    ENABLE_QUANTIZATION = os.getenv("ENABLE_QUANTIZATION", "true").lower() == "true"
    USE_8BIT = os.getenv("USE_8BIT", "true").lower() == "true"
    USE_4BIT = os.getenv("USE_4BIT", "false").lower() == "true"  # Only for large models
    
    # Generation settings
    DEFAULT_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    DEFAULT_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))
    
    # Fallback to OpenAI if local fails
    FALLBACK_TO_OPENAI = os.getenv("FALLBACK_TO_OPENAI", "true").lower() == "true"
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    
    @classmethod
    def get_model_for_use_case(cls, use_case: str) -> str:
        """Get the appropriate model for a use case"""
        return cls.MODELS.get(use_case, cls.DEFAULT_MODEL)
    
    @classmethod
    def is_local_available(cls) -> bool:
        """Check if local LLM is configured and available"""
        return cls.USE_LOCAL_LLM

