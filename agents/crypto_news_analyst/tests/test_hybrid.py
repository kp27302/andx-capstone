def test_math():
    from agents.crypto_news_analyst.app.services.scoring import hybrid_sentiment
    assert abs(hybrid_sentiment(1.0, -1.0) - 0.4) < 1e-6
