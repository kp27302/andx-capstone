"""News Agent TOON Token"""
from .base_token import BaseToken
from typing import Dict, Any, List
from datetime import datetime

class NewsAgentToken(BaseToken):
    """Token containing news sentiment analysis"""
    
    def __init__(
        self,
        symbol: str,
        articles: List[Dict],
        sentiment_scores: Dict[str, float],
        aggregated_sentiment: Dict[str, float],
        timestamp: datetime = None
    ):
        super().__init__("NewsAgent", timestamp)
        self.symbol = symbol
        self.articles = articles
        self.sentiment_scores = sentiment_scores
        self.aggregated_sentiment = aggregated_sentiment
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for TOON encoding"""
        data_dict = {
            'timestamp': self.timestamp.isoformat(),
            'agent_name': self.agent_name,
            'symbol': self.symbol,
            'total_articles': len(self.articles),
            'aggregated_sentiment': self.aggregated_sentiment,
            'sentiment_distribution': self._get_sentiment_distribution(),
            'sample_articles': self.articles[:5] if self.articles else []
        }
        return data_dict
    
    def _get_sentiment_distribution(self) -> Dict[str, int]:
        """Get distribution of sentiment labels"""
        distribution = {'positive': 0, 'negative': 0, 'neutral': 0}
        for score in self.sentiment_scores.values():
            if score > 0.1:
                distribution['positive'] += 1
            elif score < -0.1:
                distribution['negative'] += 1
            else:
                distribution['neutral'] += 1
        return distribution

