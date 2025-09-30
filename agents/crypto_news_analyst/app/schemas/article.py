from pydantic import BaseModel
from typing import List, Literal, Optional, Dict, Any

COINS = Literal["BTC","ETH","DOGE","ADA","LINK","USDT"]

class ArticleRaw(BaseModel):
    id: str
    url: str
    domain: str
    source_type: Literal["publisher","aggregator","social"]
    title: str
    raw_text: str
    lang: str = "en"
    tickers: List[COINS]
    author: Optional[str] = None
    published_at: str
    first_seen_at: str

class Topic(BaseModel):
    label: str
    weight: float

class Entity(BaseModel):
    name: str
    type: Literal["ORG","PERSON","PROTOCOL","EXCHANGE","REGULATOR"]
    salience: float
    linked_tickers: List[COINS]

class LLMOut(BaseModel):
    sentiment: Dict[str, Any]
    topics: List[Topic]
    entities: List[Entity]
    impact_notes: str
    novelty: Dict[str, Any]
    reliability_flags: Dict[str, Any]

class HybridResult(BaseModel):
    coin: COINS
    S_bert: float
    S_llm: float
    S_final: float
    weights: Dict[str, float]
    topics: List[Topic]
    entities: List[Entity]
    impact_notes: str
    novelty: Dict[str, Any]
    reliability: Dict[str, Any]
