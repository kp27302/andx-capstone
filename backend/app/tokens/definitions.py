"""Agent Token Definitions - Consolidated data structures"""
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from datetime import datetime
import pandas as pd
from app.utils.toon_encoder import TOONEncoder

class BaseToken(ABC):
    """Base class for all agent tokens in TOON format"""
    
    def __init__(self, agent_name: str, timestamp: datetime = None):
        self.agent_name = agent_name
        self.timestamp = timestamp or datetime.now()
        self.data = {}
    
    @abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        """Convert token to dictionary"""
        pass
    
    def to_toon(self) -> str:
        """Convert token to TOON format string"""
        data_dict = self.to_dict()
        return TOONEncoder.encode(data_dict, name=f"{self.agent_name}Token")
    
    def to_json(self) -> str:
        """Convert token to JSON string"""
        import json
        return json.dumps(self.to_dict(), default=str, indent=2)
    
    def __str__(self) -> str:
        return self.to_toon()
    
    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(agent={self.agent_name}, timestamp={self.timestamp})>"

class MarketAgentToken(BaseToken):
    """Token containing market data and technical indicators"""
    
    def __init__(
        self,
        symbol: str,
        data: pd.DataFrame,
        indicators: Dict[str, pd.Series],
        preprocessing_applied: List[str],
        validation_result: Dict,
        feature_analysis: Dict = None,
        analytical_insights: Dict = None,
        timestamp: datetime = None
    ):
        super().__init__("MarketAgent", timestamp)
        self.symbol = symbol
        self.data = data
        self.indicators = indicators
        self.preprocessing_applied = preprocessing_applied
        self.validation_result = validation_result
        self.feature_analysis = feature_analysis or {}
        self.analytical_insights = analytical_insights or {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for TOON encoding"""
        # Convert DataFrame to dict format
        data_dict = {
            'timestamp': self.timestamp.isoformat(),
            'agent_name': self.agent_name,
            'symbol': self.symbol,
            'data_points': len(self.data),
            'columns': list(self.data.columns),
            'date_range': {
                'start': self.data.index[0].isoformat() if isinstance(self.data.index, pd.DatetimeIndex) else str(self.data.index[0]),
                'end': self.data.index[-1].isoformat() if isinstance(self.data.index, pd.DatetimeIndex) else str(self.data.index[-1])
            },
            'indicators': list(self.indicators.keys()),
            'preprocessing': self.preprocessing_applied,
            'validation': {
                'valid': self.validation_result.get('valid', False),
                'quality_score': self.validation_result.get('quality_score', 0.0),
                'issues_count': len(self.validation_result.get('issues', [])),
                'warnings_count': len(self.validation_result.get('warnings', []))
            },
            'feature_analysis': {
                'top_features': self.analytical_insights.get('top_features', []),
                'recommended_features': self.feature_analysis.get('recommended_features', []),
                'market_regime': self.analytical_insights.get('market_regime', 'unknown'),
                'trend_assessment': self.analytical_insights.get('trend_assessment', 'unknown')
            },
            'analytical_insights': self.analytical_insights,
            'sample_data': self._get_sample_data()
        }
        return data_dict
    
    def _get_sample_data(self) -> List[Dict]:
        """Get sample data points (first and last 5)"""
        if self.data.empty:
            return []
        
        sample = []
        # First 5
        for idx in self.data.head(5).index:
            row = self.data.loc[idx].to_dict()
            row['timestamp'] = idx.isoformat() if isinstance(idx, pd.Timestamp) else str(idx)
            sample.append(row)
        
        # Last 5 (if different from first)
        if len(self.data) > 5:
            for idx in self.data.tail(5).index:
                if idx not in self.data.head(5).index:
                    row = self.data.loc[idx].to_dict()
                    row['timestamp'] = idx.isoformat() if isinstance(idx, pd.Timestamp) else str(idx)
                    sample.append(row)
        
        return sample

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

class OnChainAgentToken(BaseToken):
    """Token containing on-chain analytics data"""
    
    def __init__(
        self,
        symbol: str,
        data: pd.DataFrame,
        metrics: Dict[str, float],
        feature_analysis: Dict = None,
        analytical_insights: Dict = None,
        price_prediction: Dict = None,
        timestamp: datetime = None
    ):
        super().__init__("OnChainAgent", timestamp)
        self.symbol = symbol
        self.data = data
        self.metrics = metrics
        self.feature_analysis = feature_analysis or {}
        self.analytical_insights = analytical_insights or {}
        self.price_prediction = price_prediction or {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for TOON encoding"""
        data_dict = {
            'timestamp': self.timestamp.isoformat(),
            'agent_name': self.agent_name,
            'symbol': self.symbol,
            'data_points': len(self.data),
            'metrics': self.metrics,
            'date_range': {
                'start': self.data.index[0].isoformat() if isinstance(self.data.index, pd.DatetimeIndex) else str(self.data.index[0]),
                'end': self.data.index[-1].isoformat() if isinstance(self.data.index, pd.DatetimeIndex) else str(self.data.index[-1])
            },
            'feature_analysis': {
                'top_features': self.analytical_insights.get('top_features', []),
                'recommended_features': self.feature_analysis.get('recommended_features', []),
                'onchain_regime': self.analytical_insights.get('onchain_regime', 'unknown')
            },
            'analytical_insights': self.analytical_insights,
            'price_prediction': self.price_prediction,
            'sample_data': self._get_sample_data()
        }
        return data_dict
    
    def _get_sample_data(self) -> List[Dict]:
        """Get sample data points"""
        if self.data.empty:
            return []
        
        sample = []
        for idx in self.data.head(10).index:
            row = self.data.loc[idx].to_dict()
            row['timestamp'] = idx.isoformat() if isinstance(idx, pd.Timestamp) else str(idx)
            sample.append(row)
        
        return sample

class TradingAgentToken(BaseToken):
    """Token containing trading recommendation"""
    
    def __init__(
        self,
        symbol: str,
        recommendation: str,  # BUY, SELL, HOLD
        confidence: float,
        reasoning: str,
        position_size: Dict[str, float],
        risk_assessment: Dict[str, Any],
        price_prediction: Dict[str, float],
        timestamp: datetime = None
    ):
        super().__init__("TradingAgent", timestamp)
        self.symbol = symbol
        self.recommendation = recommendation
        self.confidence = confidence
        self.reasoning = reasoning
        self.position_size = position_size
        self.risk_assessment = risk_assessment
        self.price_prediction = price_prediction
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for TOON encoding"""
        data_dict = {
            'timestamp': self.timestamp.isoformat(),
            'agent_name': self.agent_name,
            'symbol': self.symbol,
            'recommendation': self.recommendation,
            'confidence': self.confidence,
            'reasoning': self.reasoning,
            'position_size': self.position_size,
            'risk_assessment': self.risk_assessment,
            'price_prediction': self.price_prediction
        }
        return data_dict
