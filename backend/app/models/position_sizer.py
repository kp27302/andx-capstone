"""ATR-based dynamic position sizing"""
import pandas as pd
import numpy as np
from typing import Dict

class PositionSizer:
    """Calculate position sizes based on ATR and volatility"""
    
    def __init__(
        self,
        base_risk_per_trade: float = 0.02,  # 2% base risk
        atr_multiplier: float = 2.0,
        max_position_size: float = 0.25  # 25% max
    ):
        self.base_risk_per_trade = base_risk_per_trade
        self.atr_multiplier = atr_multiplier
        self.max_position_size = max_position_size
    
    def calculate_position_size(
        self,
        portfolio_value: float,
        current_price: float,
        atr: float,
        stop_loss_pct: float = None
    ) -> Dict[str, float]:
        """Calculate position size based on ATR"""
        # Use ATR to determine stop loss if not provided
        if stop_loss_pct is None:
            stop_loss_pct = (atr * self.atr_multiplier) / current_price
        
        # Calculate risk amount
        risk_amount = portfolio_value * self.base_risk_per_trade
        
        # Calculate position size
        stop_loss_price = current_price * (1 - stop_loss_pct)
        risk_per_unit = current_price - stop_loss_price
        
        if risk_per_unit <= 0:
            return {
                'position_size': 0,
                'position_value': 0,
                'risk_pct': 0,
                'stop_loss_price': stop_loss_price
            }
        
        position_size = risk_amount / risk_per_unit
        position_value = position_size * current_price
        
        # Apply max position size limit
        max_value = portfolio_value * self.max_position_size
        if position_value > max_value:
            position_value = max_value
            position_size = position_value / current_price
        
        # Calculate actual risk
        actual_risk_pct = (position_value * stop_loss_pct) / portfolio_value
        
        return {
            'position_size': float(position_size),
            'position_value': float(position_value),
            'risk_pct': float(actual_risk_pct),
            'stop_loss_price': float(stop_loss_price),
            'stop_loss_pct': float(stop_loss_pct * 100)
        }

