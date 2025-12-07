"""Strategy Selector - Recommends optimal trading strategy based on market conditions."""
from typing import Dict, List, Optional
from datetime import datetime
import pandas as pd
import numpy as np

from .base_strategy import (
    BaseStrategy,
    AlgorithmicStrategy,
    ScalpingStrategy,
    TrendTradingStrategy,
    SwingTradingStrategy,
    BreakoutStrategy,
    RangeTradingStrategy
)


class StrategySelector:
    """Selects optimal trading strategy based on market conditions."""
    
    def __init__(self):
        # Initialize all strategies
        self.strategies = {
            # Tier 1 - Dominant strategies
            "algorithmic": AlgorithmicStrategy(),
            "scalping": ScalpingStrategy(),
            "trend_trading": TrendTradingStrategy(),
            # Tier 2 - Secondary strategies
            "swing_trading": SwingTradingStrategy(),
            "breakout": BreakoutStrategy(),
            # Tier 3 - Situational strategies
            "range_trading": RangeTradingStrategy(),
        }
        
        self.tier_weights = {
            1: 1.0,   # Dominant
            2: 0.8,   # Secondary
            3: 0.6    # Situational
        }
    
    def analyze_market_conditions(
        self,
        price_data: pd.DataFrame,
        indicators: Dict
    ) -> Dict:
        """Analyze current market conditions."""
        conditions = {
            "volatility": 0,
            "trend_strength": 0,
            "trend_direction": "neutral",
            "volume_ratio": 1,
            "market_regime": "unknown",
            "timestamp": datetime.now().isoformat()
        }
        
        if price_data.empty or len(price_data) < 20:
            return conditions
        
        # Calculate volatility (ATR-based)
        atr = indicators.get('atr')
        if atr is not None and len(atr) > 0:
            current_price = price_data['close'].iloc[-1]
            conditions["volatility"] = atr.iloc[-1] / current_price
        else:
            # Fallback: use standard deviation
            returns = price_data['close'].pct_change().dropna()
            conditions["volatility"] = returns.std()
        
        # Calculate trend strength using ADX-like approach
        sma_20 = indicators.get('sma_20')
        sma_50 = indicators.get('sma_50')
        if sma_20 is not None and sma_50 is not None:
            if len(sma_20) > 0 and len(sma_50) > 0:
                trend_diff = abs(sma_20.iloc[-1] - sma_50.iloc[-1]) / price_data['close'].iloc[-1]
                conditions["trend_strength"] = min(trend_diff * 10, 1.0)
                
                if sma_20.iloc[-1] > sma_50.iloc[-1]:
                    conditions["trend_direction"] = "bullish"
                else:
                    conditions["trend_direction"] = "bearish"
        
        # Volume analysis
        if 'volume' in price_data.columns:
            avg_volume = price_data['volume'].rolling(20).mean().iloc[-1]
            if avg_volume > 0:
                conditions["volume_ratio"] = price_data['volume'].iloc[-1] / avg_volume
        
        # Determine market regime
        vol = conditions["volatility"]
        trend = conditions["trend_strength"]
        
        if vol > 0.04:
            if trend > 0.5:
                conditions["market_regime"] = "trending_volatile"
            else:
                conditions["market_regime"] = "choppy"
        elif vol > 0.02:
            if trend > 0.3:
                conditions["market_regime"] = "trending"
            else:
                conditions["market_regime"] = "consolidating"
        else:
            if trend > 0.2:
                conditions["market_regime"] = "slow_trend"
            else:
                conditions["market_regime"] = "range_bound"
        
        return conditions
    
    def select_strategy(
        self,
        price_data: pd.DataFrame,
        indicators: Dict,
        market_conditions: Optional[Dict] = None,
        user_risk_tolerance: str = "medium"
    ) -> Dict:
        """
        Select the optimal strategy based on market conditions.
        
        Args:
            price_data: OHLCV DataFrame
            indicators: Technical indicators dict
            market_conditions: Pre-computed conditions (optional)
            user_risk_tolerance: "low", "medium", or "high"
        
        Returns:
            Dict with recommended strategy and alternatives
        """
        # Analyze conditions if not provided
        if market_conditions is None:
            market_conditions = self.analyze_market_conditions(price_data, indicators)
        
        regime = market_conditions.get("market_regime", "unknown")
        volatility = market_conditions.get("volatility", 0)
        trend_strength = market_conditions.get("trend_strength", 0)
        
        # Score each strategy based on conditions
        strategy_scores = {}
        
        for name, strategy in self.strategies.items():
            score = 0
            
            # Check if conditions are suitable
            if strategy.validate_conditions(market_conditions):
                score += 0.3
            
            # Match strategy to regime
            if regime == "trending" or regime == "trending_volatile":
                if name in ["trend_trading", "algorithmic"]:
                    score += 0.4
                elif name == "scalping" and volatility > 0.03:
                    score += 0.3
            elif regime == "consolidating":
                if name in ["swing_trading", "breakout"]:
                    score += 0.4
            elif regime == "range_bound":
                if name == "range_trading":
                    score += 0.5
            elif regime == "choppy":
                if name == "scalping":
                    score += 0.3
                # Reduce confidence for trend strategies
                if name == "trend_trading":
                    score -= 0.2
            
            # Risk tolerance adjustment
            if user_risk_tolerance == "low":
                if strategy.risk_level == "low":
                    score += 0.2
                elif strategy.risk_level == "high":
                    score -= 0.3
            elif user_risk_tolerance == "high":
                if strategy.risk_level == "high":
                    score += 0.1
            
            # Apply tier weight
            score *= self.tier_weights.get(strategy.tier, 1.0)
            
            strategy_scores[name] = max(score, 0)
        
        # Sort by score
        sorted_strategies = sorted(
            strategy_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Get top strategy
        if sorted_strategies:
            best_name, best_score = sorted_strategies[0]
            best_strategy = self.strategies[best_name]
            
            # Generate signal from best strategy
            signal = best_strategy.generate_signal(price_data, indicators, market_conditions)
            
            return {
                "recommended_strategy": best_name,
                "strategy_info": best_strategy.to_dict(),
                "confidence": min(best_score + 0.3, 0.95),
                "signal": signal,
                "market_conditions": market_conditions,
                "alternatives": [
                    {
                        "name": name,
                        "score": score,
                        "tier": self.strategies[name].tier
                    }
                    for name, score in sorted_strategies[1:4]
                ],
                "timestamp": datetime.now().isoformat()
            }
        
        return {
            "recommended_strategy": "hold",
            "confidence": 0.3,
            "signal": {"signal": "HOLD", "confidence": 0.3},
            "market_conditions": market_conditions,
            "alternatives": [],
            "timestamp": datetime.now().isoformat()
        }
    
    def get_all_signals(
        self,
        price_data: pd.DataFrame,
        indicators: Dict,
        market_conditions: Optional[Dict] = None
    ) -> Dict:
        """Get signals from all strategies for comparison."""
        if market_conditions is None:
            market_conditions = self.analyze_market_conditions(price_data, indicators)
        
        signals = {}
        for name, strategy in self.strategies.items():
            try:
                signal = strategy.generate_signal(price_data, indicators, market_conditions)
                signals[name] = signal
            except Exception as e:
                signals[name] = {
                    "signal": "ERROR",
                    "error": str(e),
                    "strategy": name
                }
        
        return {
            "signals": signals,
            "market_conditions": market_conditions,
            "timestamp": datetime.now().isoformat()
        }
    
    def get_strategy_by_name(self, name: str) -> Optional[BaseStrategy]:
        """Get a specific strategy by name."""
        return self.strategies.get(name)
    
    def list_strategies(self) -> List[Dict]:
        """List all available strategies."""
        return [
            {
                "name": name,
                **strategy.to_dict()
            }
            for name, strategy in self.strategies.items()
        ]


# Global instance
_strategy_selector: Optional[StrategySelector] = None


def get_strategy_selector() -> StrategySelector:
    """Get or create the global StrategySelector instance."""
    global _strategy_selector
    if _strategy_selector is None:
        _strategy_selector = StrategySelector()
    return _strategy_selector

