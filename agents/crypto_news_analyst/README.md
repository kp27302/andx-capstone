Run: uvicorn agents.crypto_news_analyst.app.main:app --reload
POST /v1/analyze with: {coin,title,text,domain,source_type,published_at,sim_scores_7d,known_tickers}
FinBERT provides base polarity; Qwen/DeepSeek adds topics/entities/impact; S_final combines with weights.
