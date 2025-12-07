"""Base Strategy Class - Foundation for all trading strategies"""
from abc import ABC, abstractmethod
from typing import Dict, Optional, Literal
from datetime import datetime
import pandas as pd


class BaseStrategy(ABC):
    """Abstract base class for trading strategies."""
    
    # Strategy metadata
    name: str = "base"
    tier: int = 1  # 1=Dominant, 2=Secondary, 3=Situational
    description: str = ""
    suitable_conditions: list = []
    risk_level: Literal["low", "medium", "high"] = "medium"
    
    def __init__(self):
        self.last_signal = None
        self.last_signal_time = None
    
    @abstractmethod
    def generate_signal(
        self,
        price_data: pd.DataFrame,
        indicators: Dict,
        market_conditions: Dict
    ) -> Dict:
        """
        Generate trading signal based on strategy logic.
        
        Args:
            price_data: OHLCV DataFrame
            indicators: Dict of technical indicators
            market_conditions: Current market state (volatility, trend, etc.)
        
        Returns:
            Dict with signal, confidence, entry, stop_loss, take_profit
        """
        pass
    
    def validate_conditions(self, market_conditions: Dict) -> bool:
        """Check if market conditions are suitable for this strategy."""
        return True
    
    def calculate_position_size(
        self,
        portfolio_value: float,
        risk_per_trade: float = 0.02,
        stop_loss_pct: float = 0.05
    ) -> float:
        """Calculate position size based on risk management."""
        risk_amount = portfolio_value * risk_per_trade
        position_size = risk_amount / stop_loss_pct
        return min(position_size, portfolio_value * 0.25)  # Max 25% per trade
    
    def to_dict(self) -> Dict:
        """Convert strategy info to dict."""
        return {
            "name": self.name,
            "tier": self.tier,
            "description": self.description,
            "suitable_conditions": self.suitable_conditions,
            "risk_level": self.risk_level
        }


class AlgorithmicStrategy(BaseStrategy):
    """Tier 1: Algorithmic Trading - Bot-driven signals using multiple indicators."""
    
    name = "algorithmic"
    tier = 1
    description = "Bot-driven trading using RSI, MACD, and Bollinger Bands"
    suitable_conditions = ["trending", "high_volume", "clear_direction"]
    risk_level = "medium"
    
    def generate_signal(
        self,
        price_data: pd.DataFrame,
        indicators: Dict,
        market_conditions: Dict
    ) -> Dict:
        """Generate signal using RSI, MACD, BB combination."""
        signal = "HOLD"
        confidence = 0.5
        reasons = []
        
        # RSI analysis
        rsi = indicators.get('rsi')
        if rsi is not None and len(rsi) > 0:
            current_rsi = rsi.iloc[-1]
            if current_rsi < 30:
                signal = "BUY"
                confidence += 0.15
                reasons.append(f"RSI oversold ({current_rsi:.1f})")
            elif current_rsi > 70:
                signal = "SELL"
                confidence += 0.15
                reasons.append(f"RSI overbought ({current_rsi:.1f})")
        
        # MACD analysis
        macd = indicators.get('macd')
        macd_signal = indicators.get('macd_signal')
        if macd is not None and macd_signal is not None:
            if len(macd) > 1 and len(macd_signal) > 1:
                macd_cross = macd.iloc[-1] - macd_signal.iloc[-1]
                prev_cross = macd.iloc[-2] - macd_signal.iloc[-2]
                
                if macd_cross > 0 and prev_cross <= 0:
                    if signal == "BUY":
                        confidence += 0.15
                    else:
                        signal = "BUY"
                        confidence += 0.1
                    reasons.append("MACD bullish crossover")
                elif macd_cross < 0 and prev_cross >= 0:
                    if signal == "SELL":
                        confidence += 0.15
                    else:
                        signal = "SELL"
                        confidence += 0.1
                    reasons.append("MACD bearish crossover")
        
        # Bollinger Bands analysis
        bb_high = indicators.get('bb_high')
        bb_low = indicators.get('bb_low')
        if bb_high is not None and bb_low is not None and not price_data.empty:
            current_price = price_data['close'].iloc[-1]
            if current_price < bb_low.iloc[-1]:
                if signal == "BUY":
                    confidence += 0.1
                reasons.append("Price below lower BB")
            elif current_price > bb_high.iloc[-1]:
                if signal == "SELL":
                    confidence += 0.1
                reasons.append("Price above upper BB")
        
        # Calculate entry, stop loss, take profit
        current_price = price_data['close'].iloc[-1] if not price_data.empty else 0
        atr = indicators.get('atr')
        atr_value = atr.iloc[-1] if atr is not None and len(atr) > 0 else current_price * 0.02
        
        if signal == "BUY":
            entry = current_price
            stop_loss = current_price - (atr_value * 2)
            take_profit = current_price + (atr_value * 3)
        elif signal == "SELL":
            entry = current_price
            stop_loss = current_price + (atr_value * 2)
            take_profit = current_price - (atr_value * 3)
        else:
            entry = current_price
            stop_loss = current_price * 0.95
            take_profit = current_price * 1.05
        
        return {
            "signal": signal,
            "confidence": min(confidence, 0.95),
            "entry": entry,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "reasons": reasons,
            "strategy": self.name,
            "tier": self.tier,
            "timestamp": datetime.now().isoformat()
        }


class ScalpingStrategy(BaseStrategy):
    """Tier 1: Scalping - Quick trades on micro-movements."""
    
    name = "scalping"
    tier = 1
    description = "Quick trades exploiting small price movements"
    suitable_conditions = ["high_volatility", "high_volume", "tight_spread"]
    risk_level = "high"
    
    def generate_signal(
        self,
        price_data: pd.DataFrame,
        indicators: Dict,
        market_conditions: Dict
    ) -> Dict:
        """Generate scalping signal based on short-term momentum."""
        signal = "HOLD"
        confidence = 0.5
        reasons = []
        
        if price_data.empty or len(price_data) < 10:
            return {
                "signal": "HOLD",
                "confidence": 0.3,
                "reasons": ["Insufficient data for scalping"],
                "strategy": self.name,
                "tier": self.tier
            }
        
        # Short-term momentum (last 5 candles)
        recent_returns = price_data['close'].pct_change().tail(5)
        momentum = recent_returns.mean()
        
        if momentum > 0.002:  # >0.2% average gain
            signal = "BUY"
            confidence = 0.6 + min(momentum * 10, 0.2)
            reasons.append(f"Strong short-term momentum ({momentum*100:.2f}%)")
        elif momentum < -0.002:
            signal = "SELL"
            confidence = 0.6 + min(abs(momentum) * 10, 0.2)
            reasons.append(f"Negative short-term momentum ({momentum*100:.2f}%)")
        
        # Volume confirmation
        if 'volume' in price_data.columns:
            vol_ratio = price_data['volume'].iloc[-1] / price_data['volume'].rolling(20).mean().iloc[-1]
            if vol_ratio > 1.5:
                confidence += 0.1
                reasons.append(f"High volume ({vol_ratio:.1f}x average)")
        
        current_price = price_data['close'].iloc[-1]
        
        # Tight stops for scalping
        return {
            "signal": signal,
            "confidence": min(confidence, 0.9),
            "entry": current_price,
            "stop_loss": current_price * (0.995 if signal == "BUY" else 1.005),
            "take_profit": current_price * (1.01 if signal == "BUY" else 0.99),
            "reasons": reasons,
            "strategy": self.name,
            "tier": self.tier,
            "timestamp": datetime.now().isoformat()
        }
    
    def validate_conditions(self, market_conditions: Dict) -> bool:
        """Scalping needs high volatility and volume."""
        volatility = market_conditions.get('volatility', 0)
        volume_ratio = market_conditions.get('volume_ratio', 1)
        return volatility > 0.02 and volume_ratio > 1.2


class TrendTradingStrategy(BaseStrategy):
    """Tier 1: Trend Trading - Following directional market phases."""
    
    name = "trend_trading"
    tier = 1
    description = "Following established market trends using moving averages"
    suitable_conditions = ["trending", "clear_direction", "sustained_momentum"]
    risk_level = "medium"
    
    def generate_signal(
        self,
        price_data: pd.DataFrame,
        indicators: Dict,
        market_conditions: Dict
    ) -> Dict:
        """Generate trend-following signal."""
        signal = "HOLD"
        confidence = 0.5
        reasons = []
        
        # Moving average crossovers
        sma_20 = indicators.get('sma_20')
        sma_50 = indicators.get('sma_50')
        sma_200 = indicators.get('sma_200')
        
        if sma_20 is not None and sma_50 is not None:
            if len(sma_20) > 1 and len(sma_50) > 1:
                # Golden cross / Death cross
                if sma_20.iloc[-1] > sma_50.iloc[-1] and sma_20.iloc[-2] <= sma_50.iloc[-2]:
                    signal = "BUY"
                    confidence = 0.75
                    reasons.append("Golden cross (SMA20 > SMA50)")
                elif sma_20.iloc[-1] < sma_50.iloc[-1] and sma_20.iloc[-2] >= sma_50.iloc[-2]:
                    signal = "SELL"
                    confidence = 0.75
                    reasons.append("Death cross (SMA20 < SMA50)")
                elif sma_20.iloc[-1] > sma_50.iloc[-1]:
                    signal = "BUY"
                    confidence = 0.6
                    reasons.append("Uptrend (SMA20 > SMA50)")
                else:
                    signal = "SELL"
                    confidence = 0.6
                    reasons.append("Downtrend (SMA20 < SMA50)")
        
        # Long-term trend confirmation
        if sma_200 is not None and not price_data.empty:
            current_price = price_data['close'].iloc[-1]
            if current_price > sma_200.iloc[-1]:
                if signal == "BUY":
                    confidence += 0.1
                reasons.append("Above 200 SMA (bullish)")
            else:
                if signal == "SELL":
                    confidence += 0.1
                reasons.append("Below 200 SMA (bearish)")
        
        current_price = price_data['close'].iloc[-1] if not price_data.empty else 0
        atr = indicators.get('atr')
        atr_value = atr.iloc[-1] if atr is not None and len(atr) > 0 else current_price * 0.03
        
        return {
            "signal": signal,
            "confidence": min(confidence, 0.9),
            "entry": current_price,
            "stop_loss": current_price - (atr_value * 2.5) if signal == "BUY" else current_price + (atr_value * 2.5),
            "take_profit": current_price + (atr_value * 4) if signal == "BUY" else current_price - (atr_value * 4),
            "reasons": reasons,
            "strategy": self.name,
            "tier": self.tier,
            "timestamp": datetime.now().isoformat()
        }


class SwingTradingStrategy(BaseStrategy):
    """Tier 2: Swing Trading - Medium-term trades in volatile markets."""
    
    name = "swing_trading"
    tier = 2
    description = "Capturing medium-term price swings over days to weeks"
    suitable_conditions = ["medium_volatility", "range_bound", "clear_support_resistance"]
    risk_level = "medium"
    
    def generate_signal(
        self,
        price_data: pd.DataFrame,
        indicators: Dict,
        market_conditions: Dict
    ) -> Dict:
        """Generate swing trading signal."""
        signal = "HOLD"
        confidence = 0.5
        reasons = []
        
        if price_data.empty or len(price_data) < 20:
            return {
                "signal": "HOLD",
                "confidence": 0.3,
                "reasons": ["Insufficient data"],
                "strategy": self.name,
                "tier": self.tier
            }
        
        # Support/Resistance levels
        recent_high = price_data['high'].tail(20).max()
        recent_low = price_data['low'].tail(20).min()
        current_price = price_data['close'].iloc[-1]
        
        price_range = recent_high - recent_low
        position_in_range = (current_price - recent_low) / price_range if price_range > 0 else 0.5
        
        # RSI for timing
        rsi = indicators.get('rsi')
        rsi_value = rsi.iloc[-1] if rsi is not None and len(rsi) > 0 else 50
        
        if position_in_range < 0.3 and rsi_value < 40:
            signal = "BUY"
            confidence = 0.7
            reasons.append(f"Near support ({position_in_range*100:.0f}% of range)")
            reasons.append(f"RSI low ({rsi_value:.0f})")
        elif position_in_range > 0.7 and rsi_value > 60:
            signal = "SELL"
            confidence = 0.7
            reasons.append(f"Near resistance ({position_in_range*100:.0f}% of range)")
            reasons.append(f"RSI high ({rsi_value:.0f})")
        
        return {
            "signal": signal,
            "confidence": min(confidence, 0.85),
            "entry": current_price,
            "stop_loss": recent_low * 0.98 if signal == "BUY" else recent_high * 1.02,
            "take_profit": recent_high * 0.98 if signal == "BUY" else recent_low * 1.02,
            "reasons": reasons,
            "strategy": self.name,
            "tier": self.tier,
            "timestamp": datetime.now().isoformat()
        }


class BreakoutStrategy(BaseStrategy):
    """Tier 2: Breakout Trading - Trading liquidity zone breaks."""
    
    name = "breakout"
    tier = 2
    description = "Trading breakouts from consolidation zones"
    suitable_conditions = ["consolidation", "decreasing_volatility", "volume_buildup"]
    risk_level = "high"
    
    def generate_signal(
        self,
        price_data: pd.DataFrame,
        indicators: Dict,
        market_conditions: Dict
    ) -> Dict:
        """Generate breakout signal."""
        signal = "HOLD"
        confidence = 0.5
        reasons = []
        
        if price_data.empty or len(price_data) < 20:
            return {
                "signal": "HOLD",
                "confidence": 0.3,
                "reasons": ["Insufficient data"],
                "strategy": self.name,
                "tier": self.tier
            }
        
        # Bollinger Bands for breakout detection
        bb_high = indicators.get('bb_high')
        bb_low = indicators.get('bb_low')
        current_price = price_data['close'].iloc[-1]
        
        if bb_high is not None and bb_low is not None:
            bb_width = (bb_high.iloc[-1] - bb_low.iloc[-1]) / current_price
            
            # Breakout above upper band
            if current_price > bb_high.iloc[-1]:
                signal = "BUY"
                confidence = 0.7
                reasons.append("Breakout above upper Bollinger Band")
            # Breakdown below lower band
            elif current_price < bb_low.iloc[-1]:
                signal = "SELL"
                confidence = 0.7
                reasons.append("Breakdown below lower Bollinger Band")
            
            # Squeeze detection (tight bands)
            if bb_width < 0.03:
                confidence += 0.1
                reasons.append(f"BB squeeze detected ({bb_width*100:.1f}% width)")
        
        # Volume confirmation
        if 'volume' in price_data.columns:
            vol_ratio = price_data['volume'].iloc[-1] / price_data['volume'].rolling(20).mean().iloc[-1]
            if vol_ratio > 2:
                confidence += 0.15
                reasons.append(f"Volume surge ({vol_ratio:.1f}x)")
        
        atr = indicators.get('atr')
        atr_value = atr.iloc[-1] if atr is not None and len(atr) > 0 else current_price * 0.03
        
        return {
            "signal": signal,
            "confidence": min(confidence, 0.9),
            "entry": current_price,
            "stop_loss": current_price - (atr_value * 1.5) if signal == "BUY" else current_price + (atr_value * 1.5),
            "take_profit": current_price + (atr_value * 3) if signal == "BUY" else current_price - (atr_value * 3),
            "reasons": reasons,
            "strategy": self.name,
            "tier": self.tier,
            "timestamp": datetime.now().isoformat()
        }


class RangeTradingStrategy(BaseStrategy):
    """Tier 3: Range Trading - Trading sideways markets."""
    
    name = "range_trading"
    tier = 3
    description = "Trading within established price ranges"
    suitable_conditions = ["low_volatility", "sideways", "clear_range"]
    risk_level = "low"
    
    def generate_signal(
        self,
        price_data: pd.DataFrame,
        indicators: Dict,
        market_conditions: Dict
    ) -> Dict:
        """Generate range trading signal."""
        signal = "HOLD"
        confidence = 0.5
        reasons = []
        
        if price_data.empty or len(price_data) < 30:
            return {
                "signal": "HOLD",
                "confidence": 0.3,
                "reasons": ["Insufficient data"],
                "strategy": self.name,
                "tier": self.tier
            }
        
        # Define range
        range_high = price_data['high'].tail(30).quantile(0.95)
        range_low = price_data['low'].tail(30).quantile(0.05)
        current_price = price_data['close'].iloc[-1]
        
        range_size = range_high - range_low
        position = (current_price - range_low) / range_size if range_size > 0 else 0.5
        
        # Buy at bottom of range, sell at top
        if position < 0.2:
            signal = "BUY"
            confidence = 0.65
            reasons.append(f"At bottom of range ({position*100:.0f}%)")
        elif position > 0.8:
            signal = "SELL"
            confidence = 0.65
            reasons.append(f"At top of range ({position*100:.0f}%)")
        
        # RSI confirmation
        rsi = indicators.get('rsi')
        if rsi is not None and len(rsi) > 0:
            rsi_value = rsi.iloc[-1]
            if signal == "BUY" and rsi_value < 35:
                confidence += 0.1
                reasons.append(f"RSI confirms oversold ({rsi_value:.0f})")
            elif signal == "SELL" and rsi_value > 65:
                confidence += 0.1
                reasons.append(f"RSI confirms overbought ({rsi_value:.0f})")
        
        return {
            "signal": signal,
            "confidence": min(confidence, 0.8),
            "entry": current_price,
            "stop_loss": range_low * 0.98 if signal == "BUY" else range_high * 1.02,
            "take_profit": range_high * 0.98 if signal == "BUY" else range_low * 1.02,
            "reasons": reasons,
            "strategy": self.name,
            "tier": self.tier,
            "timestamp": datetime.now().isoformat()
        }
    
    def validate_conditions(self, market_conditions: Dict) -> bool:
        """Range trading needs low volatility."""
        volatility = market_conditions.get('volatility', 0)
        trend_strength = market_conditions.get('trend_strength', 0)
        return volatility < 0.03 and trend_strength < 0.3

