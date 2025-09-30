import math
from ..config import settings

def hybrid_sentiment(s_bert: float, s_llm: float) -> float:
    return settings.LEXICON_WEIGHT*s_bert + settings.LLM_WEIGHT*s_llm

def time_decay(delta_seconds: float, tau_seconds: float) -> float:
    return math.exp(-delta_seconds / max(1.0, tau_seconds))

def tau_for_window(window: str) -> int:
    table = {"7d": settings.TAU_7D, "24h": settings.TAU_24H, "60m": settings.TAU_60M, "10m": settings.TAU_10M}
    return table.get(window, settings.TAU_24H)
