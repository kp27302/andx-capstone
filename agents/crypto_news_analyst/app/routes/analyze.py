from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Literal
from datetime import datetime, timezone
from ..schemas.article import HybridResult, Topic, Entity, COINS
from ..services import sentiment_bert, llm_enrich, novelty, reliability, scoring, entity_linker

router = APIRouter()

class AnalyzeIn(BaseModel):
    coin: COINS
    title: str
    text: str
    domain: str
    source_type: Literal["publisher","aggregator","social"]
    published_at: str
    sim_scores_7d: List[float] = []
    known_tickers: List[COINS] = []

def _parse_iso(ts: str) -> datetime:
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:
        return datetime.now(timezone.utc)

@router.post("/analyze", response_model=HybridResult)
def analyze(payload: AnalyzeIn):
    s_bert = float(sentiment_bert.score(payload.text or payload.title))
    llm = llm_enrich.enrich(
        title=payload.title, domain=payload.domain, source_type=payload.source_type,
        published_at=payload.published_at, text=payload.text, sim_scores=payload.sim_scores_7d,
        known_tickers=payload.known_tickers, deep=False
    )
    s_llm = float(llm.get("sentiment",{}).get("score", 0.0))
    sim_max = novelty.similarity_max(payload.sim_scores_7d)
    w_nov = novelty.novelty_weight(sim_max, threshold=scoring.settings.NOVELTY_THRESHOLD)
    rel = llm.get("reliability_flags",{}) or {}

    domain_prior = 0.7 if payload.domain else 0.5
    corroboration = 0.0
    byline_bonus = 0.05 if rel.get("claims_cited") else 0.0
    sensationalism = float(rel.get("sensational_terms",0)) * 0.1
    w_rel = reliability.reliability_weight(domain_prior, corroboration, byline_bonus, sensationalism)
    entities = [Entity(**e) for e in llm.get("entities",[])]
    w_imp = entity_linker.weight(entities, payload.coin)

    now = datetime.now(timezone.utc)
    delta_sec = max(1.0, (now - _parse_iso(payload.published_at)).total_seconds())
    w_time = scoring.time_decay(delta_sec, scoring.tau_for_window("60m"))

    s_final = scoring.hybrid_sentiment(s_bert, s_llm) * w_rel * w_nov * w_imp * w_time

    return HybridResult(
        coin=payload.coin,
        S_bert=s_bert, S_llm=s_llm, S_final=float(s_final),
        weights={"W_rel":w_rel,"W_nov":w_nov,"W_imp":w_imp,"W_time":w_time},
        topics=[Topic(**t) for t in llm.get("topics",[])],
        entities=entities,
        impact_notes=str(llm.get("impact_notes","")),
        novelty={"similarity_max":sim_max, **(llm.get("novelty",{}) or {})},
        reliability=rel
    )
