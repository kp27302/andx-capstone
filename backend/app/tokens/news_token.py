"""News Agent TOON Token"""
from .base_token import BaseToken
from typing import Dict, Any, List, Optional
from datetime import datetime

class NewsAgentToken(BaseToken):
    """Token containing news sentiment analysis"""
    
    def __init__(
        self,
        symbol: str,
        articles: List[Dict] = None,
        sentiment: str = "Neutral",
        sentiment_score: float = 0.5,
        article_count: int = 0,
        sentiment_scores: Dict[str, float] = None,
        aggregated_sentiment: Dict[str, float] = None,
        timestamp: datetime = None
    ):
        super().__init__("NewsAgent", timestamp)
        self.symbol = symbol
        self.articles = articles or []
        self.sentiment = sentiment
        self.sentiment_score = sentiment_score
        self.article_count = article_count or len(self.articles)
        # Legacy fields for backwards compatibility
        self.sentiment_scores = sentiment_scores or {}
        self.aggregated_sentiment = aggregated_sentiment or {
            'positive': sentiment_score if sentiment_score > 0.5 else 0,
            'negative': 1 - sentiment_score if sentiment_score < 0.5 else 0,
            'neutral': 0.5 if 0.45 <= sentiment_score <= 0.55 else 0
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for TOON encoding"""
        data_dict = {
            'timestamp': self.timestamp.isoformat(),
            'agent_name': self.agent_name,
            'symbol': self.symbol,
            'sentiment': self.sentiment,
            'sentiment_score': self.sentiment_score,
            'article_count': self.article_count,
            'total_articles': len(self.articles),
            'aggregated_sentiment': self.aggregated_sentiment,
            'sentiment_distribution': self._get_sentiment_distribution(),
            'sample_articles': self.articles[:5] if self.articles else []
        }
        return data_dict
    
    def _get_sentiment_distribution(self) -> Dict[str, int]:
        """Get distribution of sentiment labels"""
        distribution = {'positive': 0, 'negative': 0, 'neutral': 0}
        
        # Use articles if available - check for new sentiment structure
        for article in self.articles:
            # New structure: article['sentiment']['label'] or article['sentiment']['score']
            sentiment_data = article.get('sentiment', {})
            if isinstance(sentiment_data, dict):
                label = sentiment_data.get('label', '')
                if label in distribution:
                    distribution[label] += 1
                else:
                    # Fallback to score
                    score = sentiment_data.get('score', 0)
                    if score > 0.1:
                        distribution['positive'] += 1
                    elif score < -0.1:
                        distribution['negative'] += 1
                    else:
                        distribution['neutral'] += 1
            else:
                # Legacy: article['sentiment_score']
                score = article.get('sentiment_score', 0.5)
                if score > 0.55:
                    distribution['positive'] += 1
                elif score < 0.45:
                    distribution['negative'] += 1
                else:
                    distribution['neutral'] += 1
        
        # Fallback to sentiment_scores dict
        if not self.articles and self.sentiment_scores:
            for score in self.sentiment_scores.values():
                if score > 0.1:
                    distribution['positive'] += 1
                elif score < -0.1:
                    distribution['negative'] += 1
                else:
                    distribution['neutral'] += 1
        
        return distribution

