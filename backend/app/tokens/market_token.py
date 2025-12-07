"""Market Agent TOON Token"""
from .base_token import BaseToken
from typing import Dict, Any, List
from datetime import datetime
import pandas as pd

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

