"""Unified Risk Management Module.

Combines functionality for:
- Portfolio risk calculations
- Trade validation and circuit breakers
- Dynamic position sizing based on ATR
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from collections import defaultdict

class PositionSizer:
    """ATR-based dynamic position sizing"""
    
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


class RiskManager:
    """Comprehensive risk management system"""
    
    def __init__(
        self,
        max_portfolio_risk: float = 0.10,  # 10% max portfolio risk
        max_single_trade_risk: float = 0.02,  # 2% max per trade
        max_drawdown_limit: float = 0.15,  # 15% max drawdown
        max_correlation: float = 0.7,  # Max correlation between positions
        max_position_size: float = 0.25,  # 25% max position size
        circuit_breaker_threshold: float = 0.05,  # 5% daily loss threshold
        circuit_breaker_cooldown: int = 3600  # 1 hour cooldown
    ):
        self.max_portfolio_risk = max_portfolio_risk
        self.max_single_trade_risk = max_single_trade_risk
        self.max_drawdown_limit = max_drawdown_limit
        self.max_correlation = max_correlation
        self.max_position_size = max_position_size
        self.circuit_breaker_threshold = circuit_breaker_threshold
        self.circuit_breaker_cooldown = circuit_breaker_cooldown
        
        # State tracking
        self.positions = {}  # {symbol: position_data}
        self.trades = []
        self.daily_pnl = defaultdict(float)
        self.circuit_breaker_active = False
        self.circuit_breaker_until = None
        self.peak_portfolio_value = None
        self.current_portfolio_value = None
    
    def check_circuit_breaker(self, current_pnl: float = None) -> Dict:
        """Check if circuit breaker should be triggered"""
        now = datetime.now()
        
        # Check cooldown period
        if self.circuit_breaker_active:
            if self.circuit_breaker_until and now < self.circuit_breaker_until:
                return {
                    'active': True,
                    'reason': 'cooldown_period',
                    'until': self.circuit_breaker_until.isoformat(),
                    'message': 'Circuit breaker active - trading paused'
                }
            else:
                # Cooldown expired
                self.circuit_breaker_active = False
                self.circuit_breaker_until = None
        
        # Check daily loss
        today = now.date()
        daily_loss_pct = abs(self.daily_pnl[today]) / self.current_portfolio_value if self.current_portfolio_value else 0
        
        if daily_loss_pct >= self.circuit_breaker_threshold:
            self.circuit_breaker_active = True
            self.circuit_breaker_until = now + timedelta(seconds=self.circuit_breaker_cooldown)
            return {
                'active': True,
                'reason': 'daily_loss_threshold',
                'daily_loss_pct': daily_loss_pct * 100,
                'threshold': self.circuit_breaker_threshold * 100,
                'until': self.circuit_breaker_until.isoformat(),
                'message': f'Circuit breaker triggered: {daily_loss_pct*100:.2f}% daily loss'
            }
        
        # Check max drawdown
        if self.peak_portfolio_value and self.current_portfolio_value:
            drawdown = (self.peak_portfolio_value - self.current_portfolio_value) / self.peak_portfolio_value
            if drawdown >= self.max_drawdown_limit:
                self.circuit_breaker_active = True
                self.circuit_breaker_until = now + timedelta(seconds=self.circuit_breaker_cooldown)
                return {
                    'active': True,
                    'reason': 'max_drawdown',
                    'drawdown_pct': drawdown * 100,
                    'limit': self.max_drawdown_limit * 100,
                    'until': self.circuit_breaker_until.isoformat(),
                    'message': f'Circuit breaker triggered: {drawdown*100:.2f}% drawdown'
                }
        
        return {'active': False, 'message': 'No circuit breaker conditions met'}
    
    def calculate_correlation_risk(self, new_position: Dict, price_data: pd.DataFrame) -> Dict:
        """Calculate correlation risk with existing positions"""
        if not self.positions or price_data.empty:
            return {'risk': 'low', 'max_correlation': 0.0, 'message': 'No existing positions'}
        
        new_symbol = new_position.get('symbol')
        if new_symbol not in price_data.columns:
            return {'risk': 'unknown', 'message': 'Price data not available for correlation check'}
        
        correlations = {}
        for symbol, position in self.positions.items():
            if symbol in price_data.columns:
                corr = price_data[new_symbol].corr(price_data[symbol])
                if not np.isnan(corr):
                    correlations[symbol] = corr
        
        if not correlations:
            return {'risk': 'low', 'max_correlation': 0.0, 'message': 'No correlation data available'}
        
        max_corr = max(correlations.values())
        max_corr_symbol = max(correlations, key=correlations.get)
        
        if max_corr >= self.max_correlation:
            return {
                'risk': 'high',
                'max_correlation': max_corr,
                'correlated_symbol': max_corr_symbol,
                'threshold': self.max_correlation,
                'message': f'High correlation ({max_corr:.2f}) with {max_corr_symbol}'
            }
        else:
            return {
                'risk': 'acceptable',
                'max_correlation': max_corr,
                'correlated_symbol': max_corr_symbol,
                'message': f'Correlation acceptable ({max_corr:.2f})'
            }
    
    def calculate_portfolio_risk(self, new_position: Dict) -> Dict:
        """Calculate portfolio-level risk"""
        total_position_value = sum(p.get('value', 0) for p in self.positions.values())
        new_position_value = new_position.get('value', 0)
        
        total_after = total_position_value + new_position_value
        portfolio_value = self.current_portfolio_value or total_after
        
        if portfolio_value == 0:
            return {'risk': 'unknown', 'message': 'Portfolio value not set'}
        
        portfolio_risk_pct = total_after / portfolio_value
        
        if portfolio_risk_pct > self.max_portfolio_risk:
            return {
                'risk': 'high',
                'portfolio_risk_pct': portfolio_risk_pct * 100,
                'threshold': self.max_portfolio_risk * 100,
                'message': f'Portfolio risk ({portfolio_risk_pct*100:.2f}%) exceeds limit'
            }
        
        # Check position size
        position_size_pct = new_position_value / portfolio_value
        if position_size_pct > self.max_position_size:
            return {
                'risk': 'high',
                'position_size_pct': position_size_pct * 100,
                'threshold': self.max_position_size * 100,
                'message': f'Position size ({position_size_pct*100:.2f}%) exceeds limit'
            }
        
        return {
            'risk': 'acceptable',
            'portfolio_risk_pct': portfolio_risk_pct * 100,
            'position_size_pct': position_size_pct * 100,
            'message': 'Risk within acceptable limits'
        }
    
    def validate_trade(
        self,
        recommendation: Dict,
        position_size: Dict,
        current_portfolio_value: float,
        price_data: pd.DataFrame = None
    ) -> Dict:
        """Comprehensive trade validation"""
        self.current_portfolio_value = current_portfolio_value
        
        # Update peak portfolio value
        if self.peak_portfolio_value is None:
            self.peak_portfolio_value = current_portfolio_value
        elif current_portfolio_value > self.peak_portfolio_value:
            self.peak_portfolio_value = current_portfolio_value
        
        validation_result = {
            'approved': True,
            'warnings': [],
            'rejections': []
        }
        
        # 1. Check circuit breaker
        circuit_breaker = self.check_circuit_breaker()
        if circuit_breaker.get('active'):
            validation_result['approved'] = False
            validation_result['rejections'].append({
                'type': 'circuit_breaker',
                'message': circuit_breaker.get('message'),
                'reason': circuit_breaker.get('reason')
            })
            return validation_result
        
        # 2. Check single trade risk
        trade_risk = position_size.get('risk_pct', 0)
        if trade_risk > self.max_single_trade_risk:
            validation_result['approved'] = False
            validation_result['rejections'].append({
                'type': 'single_trade_risk',
                'risk_pct': trade_risk * 100,
                'threshold': self.max_single_trade_risk * 100,
                'message': f'Trade risk ({trade_risk*100:.2f}%) exceeds limit'
            })
        
        # 3. Check portfolio risk
        new_position = {
            'symbol': recommendation.get('symbol'),
            'value': position_size.get('position_value', 0)
        }
        portfolio_risk = self.calculate_portfolio_risk(new_position)
        if portfolio_risk.get('risk') == 'high':
            validation_result['approved'] = False
            validation_result['rejections'].append({
                'type': 'portfolio_risk',
                'message': portfolio_risk.get('message')
            })
        
        # 4. Check correlation (if price data available)
        if price_data is not None:
            correlation_risk = self.calculate_correlation_risk(new_position, price_data)
            if correlation_risk.get('risk') == 'high':
                validation_result['warnings'].append({
                    'type': 'correlation_risk',
                    'message': correlation_risk.get('message')
                })
        
        return validation_result
    
    def update_position(self, position: Dict):
        """Update or add position"""
        symbol = position.get('symbol')
        self.positions[symbol] = position
    
    def record_trade(self, trade: Dict):
        """Record executed trade"""
        self.trades.append({
            **trade,
            'timestamp': datetime.now().isoformat()
        })
        
        # Update daily P&L
        trade_date = datetime.now().date()
        pnl = trade.get('pnl', 0)
        self.daily_pnl[trade_date] += pnl
    
    def get_risk_summary(self) -> Dict:
        """Get current risk summary"""
        total_position_value = sum(p.get('value', 0) for p in self.positions.values())
        portfolio_value = self.current_portfolio_value or total_position_value
        
        drawdown = 0.0
        if self.peak_portfolio_value and portfolio_value:
            drawdown = (self.peak_portfolio_value - portfolio_value) / self.peak_portfolio_value
        
        today = datetime.now().date()
        daily_pnl_pct = (self.daily_pnl[today] / portfolio_value * 100) if portfolio_value > 0 else 0
        
        return {
            'portfolio_value': portfolio_value,
            'peak_value': self.peak_portfolio_value,
            'drawdown_pct': drawdown * 100,
            'daily_pnl_pct': daily_pnl_pct,
            'total_positions': len(self.positions),
            'circuit_breaker_active': self.circuit_breaker_active,
            'circuit_breaker_until': self.circuit_breaker_until.isoformat() if self.circuit_breaker_until else None,
            'risk_limits': {
                'max_portfolio_risk': self.max_portfolio_risk * 100,
                'max_single_trade_risk': self.max_single_trade_risk * 100,
                'max_drawdown': self.max_drawdown_limit * 100,
                'max_correlation': self.max_correlation,
                'max_position_size': self.max_position_size * 100
            }
        }
