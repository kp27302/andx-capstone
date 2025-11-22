"""GRU Training Agent TOON Token"""
from .base_token import BaseToken
from typing import Dict, Any
from datetime import datetime

class GRUTrainingAgentToken(BaseToken):
    """Token containing GRU model training results"""
    
    def __init__(
        self,
        symbol: str,
        model_path: str,
        training_metrics: Dict[str, float],
        validation_metrics: Dict[str, float],
        test_metrics: Dict[str, float],
        model_config: Dict,
        timestamp: datetime = None
    ):
        super().__init__("GRUTrainingAgent", timestamp)
        self.symbol = symbol
        self.model_path = model_path
        self.training_metrics = training_metrics
        self.validation_metrics = validation_metrics
        self.test_metrics = test_metrics
        self.model_config = model_config
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for TOON encoding"""
        data_dict = {
            'timestamp': self.timestamp.isoformat(),
            'agent_name': self.agent_name,
            'symbol': self.symbol,
            'model_path': self.model_path,
            'training_metrics': self.training_metrics,
            'validation_metrics': self.validation_metrics,
            'test_metrics': self.test_metrics,
            'model_config': self.model_config,
            'performance_summary': {
                'best_val_loss': self.validation_metrics.get('best_loss', 0.0),
                'test_loss': self.test_metrics.get('loss', 0.0),
                'test_mae': self.test_metrics.get('mae', 0.0),
                'test_accuracy': self.test_metrics.get('accuracy', 0.0)
            }
        }
        return data_dict

