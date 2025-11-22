"""Trading Agent TOON Token"""
from .base_token import BaseToken
from typing import Dict, Any, List
from datetime import datetime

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

