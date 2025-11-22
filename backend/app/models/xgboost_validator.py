"""XGBoost validator for forecast validation and feature importance"""
import xgboost as xgb
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

class XGBoostValidator:
    """XGBoost model for forecast validation and feature importance"""
    
    def __init__(self):
        self.model = None
        self.feature_importance = {}
    
    def validate_forecast(
        self,
        X: np.ndarray,
        y: np.ndarray,
        gru_predictions: np.ndarray
    ) -> Dict:
        """Validate GRU forecasts using XGBoost"""
        # Train XGBoost on same data
        self.model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        
        self.model.fit(X, y)
        
        # Get XGBoost predictions
        xgb_predictions = self.model.predict(X)
        
        # Calculate feature importance
        self.feature_importance = dict(zip(
            range(len(self.model.feature_importances_)),
            self.model.feature_importances_
        ))
        
        # Compare predictions
        gru_mae = np.mean(np.abs(gru_predictions - y))
        xgb_mae = np.mean(np.abs(xgb_predictions - y))
        
        agreement = 1 - np.mean(np.abs(gru_predictions - xgb_predictions)) / np.mean(y)
        
        return {
            'gru_mae': float(gru_mae),
            'xgb_mae': float(xgb_mae),
            'agreement': float(agreement),
            'validation_passed': agreement > 0.7,  # 70% agreement threshold
            'feature_importance': self.feature_importance
        }
    
    def get_top_features(self, n: int = 10) -> List[Tuple[int, float]]:
        """Get top N most important features"""
        sorted_features = sorted(
            self.feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return sorted_features[:n]

