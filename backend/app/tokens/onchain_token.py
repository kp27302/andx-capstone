"""OnChain Agent TOON Token"""
from .base_token import BaseToken
from typing import Dict, Any, List
from datetime import datetime
import pandas as pd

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

