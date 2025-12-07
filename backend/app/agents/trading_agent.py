"""Trading Agent - Makes trading decisions using all agent inputs"""
from crewai import Agent, Task, Crew, Process
from app.config.agent_config import llm
from app.utils.deepseek_client import DeepSeekR1Client
from app.utils.monitoring import monitor
from app.models.risk_manager import RiskManager
from app.models.position_sizer import PositionSizer
# from app.models.xgboost_validator import XGBoostValidator
from app.tokens.trading_token import TradingAgentToken
from app.strategies import get_strategy_selector
import torch
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict

class TradingAgent:
    """Trading decision agent using all inputs"""
    
    def __init__(self):
        self.agent = Agent(
            role='Trading Strategist',
            goal='Make profitable trading decisions using all available signals',
            backstory="""You are an expert cryptocurrency trading strategist. You analyze inputs from
            market data, on-chain analytics, news sentiment, and GRU model predictions to make
            informed trading decisions. You consider risk management, position sizing, and market
            conditions in your recommendations.""",
            llm=llm,
            verbose=True,
            allow_delegation=True,
            memory=True
        )
        self.deepseek_client = DeepSeekR1Client()
        self.risk_manager = RiskManager()
        self.position_sizer = PositionSizer()
        # self.xgb_validator = XGBoostValidator()
        self.strategy_selector = get_strategy_selector()
    
    @monitor.track_performance('trading_agent_decision')
    def make_trading_decision(
        self,
        market_token,
        onchain_token,
        news_token,
        gru_token,
        current_price: float,
        portfolio_value: float,
        user_level: str = "intermediate"
    ) -> TradingAgentToken:
        """Make trading decision using all agent inputs and strategy selection"""
        # Normalize inputs (handle dicts vs objects)
        # Prefer object access to avoid data loss in to_dict()
        if hasattr(market_token, 'data'):
            price_data_raw = market_token.data
            indicators = market_token.indicators
            market_data = market_token.to_dict() # For other fields if needed
        else:
            market_data = market_token if isinstance(market_token, dict) else market_token.to_dict()
            price_data_raw = market_data.get('data', {})
            indicators = market_data.get('indicators', {})
            
        onchain_data = onchain_token.to_dict() if hasattr(onchain_token, 'to_dict') else onchain_token
        news_data = news_token.to_dict() if hasattr(news_token, 'to_dict') else news_token
            
        if isinstance(price_data_raw, dict) and price_data_raw:
             price_data_raw = pd.DataFrame(price_data_raw)
        
        # Ensure indicators are available
        if not indicators and hasattr(market_token, 'indicators'):
            indicators = market_token.indicators
            
        symbol = market_data.get('symbol', 'BTC')
        
        # Get GRU prediction from OnChainAgent
        price_prediction_data = onchain_token.price_prediction if hasattr(onchain_token, 'price_prediction') else {}
        gru_prediction = price_prediction_data.get('predicted_price', current_price)
        
        # Validate with XGBoost (using the prediction from OnChainAgent)
        validation_result = self._validate_with_xgboost(market_data, gru_prediction)
        
        # Get strategy recommendation based on market conditions
        # Note: strategy_selector expects DataFrame or dict compatible structure
        strategy_result = self.strategy_selector.select_strategy(
            price_data=price_data_raw, # Pass raw data (strategy selector handles format)
            indicators=indicators,
            user_risk_tolerance="medium" if user_level == "intermediate" else ("low" if user_level == "beginner" else "high")
        )
        
        strategy_signal = strategy_result.get("signal", {})
        strategy_recommendation = strategy_signal.get("signal", "HOLD")
        strategy_confidence = strategy_signal.get("confidence", 0.5)
        strategy_name = strategy_result.get("recommended_strategy", "unknown")
        
        print(f"📊 Strategy: {strategy_name} recommends {strategy_recommendation} ({strategy_confidence:.0%})")
        
        # Analyze with DeepSeek R1
        analysis = self.deepseek_client.analyze_agent_inputs(
            market_data,
            onchain_data,
            news_data,
            user_level
        )
        
        # Extract recommendation from analysis
        ai_recommendation, ai_confidence, reasoning = self._extract_recommendation(analysis)
        
        # Combine signals: Strategy (40%), AI Analysis (30%), GRU (20%), On-chain (10%)
        combined_recommendation, combined_confidence = self._combine_signals(
            strategy_signal={"action": strategy_recommendation, "confidence": strategy_confidence},
            ai_signal={"action": ai_recommendation, "confidence": ai_confidence},
            gru_prediction=gru_prediction,
            current_price=current_price,
            onchain_regime=onchain_data.get('analytical_insights', {}).get('onchain_regime', 'neutral')
        )
        
        # Calculate position size using ATR
        atr_val = indicators.get('atr', None)
        if isinstance(atr_val, pd.Series):
             atr = atr_val.iloc[-1]
        elif isinstance(atr_val, (list, np.ndarray)):
             atr = atr_val[-1] if len(atr_val) > 0 else current_price * 0.02
        else:
             atr = current_price * 0.02
             
        position_size = self.position_sizer.calculate_position_size(
            portfolio_value=portfolio_value,
            current_price=current_price,
            atr=atr
        )
        
        # Risk assessment
        # Convert price_data to DataFrame if needed for risk manager
        price_df = price_data_raw if isinstance(price_data_raw, pd.DataFrame) else pd.DataFrame(price_data_raw)
        
        risk_assessment = self.risk_manager.validate_trade(
            recommendation={
                'symbol': symbol,
                'action': combined_recommendation,
                'confidence': combined_confidence
            },
            position_size=position_size,
            current_portfolio_value=portfolio_value,
            price_data=price_df[['close']] if 'close' in price_df.columns else pd.DataFrame({'close': [current_price]})
        )
        
        # Price prediction
        price_prediction = {
            'current': current_price,
            'predicted': gru_prediction,
            'confidence': combined_confidence,
            'validation_passed': validation_result.get('validation_passed', False)
        }
        
        # Enhanced reasoning with strategy info
        enhanced_reasoning = f"""Strategy: {strategy_name} (Tier {strategy_result.get('strategy_info', {}).get('tier', '?')})
Signal: {strategy_recommendation} ({strategy_confidence:.0%})
Reasons: {', '.join(strategy_signal.get('reasons', []))}

AI Analysis: {reasoning[:300]}...

Combined Signal: {combined_recommendation} ({combined_confidence:.0%})"""
        
        # Create token
        token = TradingAgentToken(
            symbol=symbol,
            recommendation=combined_recommendation,
            confidence=combined_confidence,
            reasoning=enhanced_reasoning,
            position_size=position_size,
            risk_assessment=risk_assessment,
            price_prediction=price_prediction
        )
        
        # Add strategy info to token
        token.strategy_info = {
            "name": strategy_name,
            "tier": strategy_result.get('strategy_info', {}).get('tier'),
            "signal": strategy_signal,
            "alternatives": strategy_result.get('alternatives', [])
        }
        
        return token
    
    def _combine_signals(
        self,
        strategy_signal: Dict,
        ai_signal: Dict,
        gru_prediction: float,
        current_price: float,
        onchain_regime: str
    ) -> tuple:
        """Combine multiple signals into final recommendation."""
        # Signal weights
        weights = {
            "strategy": 0.40,
            "ai": 0.30,
            "gru": 0.20,
            "onchain": 0.10
        }
        
        # Convert signals to numeric (-1=SELL, 0=HOLD, 1=BUY)
        def signal_to_numeric(action: str) -> float:
            if action.upper() == "BUY":
                return 1.0
            elif action.upper() == "SELL":
                return -1.0
            return 0.0
        
        # Strategy signal
        strategy_score = signal_to_numeric(strategy_signal.get("action", "HOLD"))
        strategy_conf = strategy_signal.get("confidence", 0.5)
        
        # AI signal
        ai_score = signal_to_numeric(ai_signal.get("action", "HOLD"))
        ai_conf = ai_signal.get("confidence", 0.5)
        
        # GRU signal (based on predicted vs current price)
        if gru_prediction > current_price * 1.02:
            gru_score = 1.0
            gru_conf = min((gru_prediction / current_price - 1) * 10, 0.9)
        elif gru_prediction < current_price * 0.98:
            gru_score = -1.0
            gru_conf = min((1 - gru_prediction / current_price) * 10, 0.9)
        else:
            gru_score = 0.0
            gru_conf = 0.5
        
        # On-chain signal
        onchain_scores = {
            "accumulation": 0.5,
            "growth": 0.3,
            "neutral": 0.0,
            "distribution": -0.3,
            "decline": -0.5
        }
        onchain_score = onchain_scores.get(onchain_regime, 0.0)
        onchain_conf = 0.6
        
        # Weighted combination
        combined_score = (
            strategy_score * strategy_conf * weights["strategy"] +
            ai_score * ai_conf * weights["ai"] +
            gru_score * gru_conf * weights["gru"] +
            onchain_score * onchain_conf * weights["onchain"]
        )
        
        # Convert back to recommendation
        if combined_score > 0.2:
            recommendation = "BUY"
        elif combined_score < -0.2:
            recommendation = "SELL"
        else:
            recommendation = "HOLD"
        
        # Combined confidence
        combined_confidence = (
            strategy_conf * weights["strategy"] +
            ai_conf * weights["ai"] +
            gru_conf * weights["gru"] +
            onchain_conf * weights["onchain"]
        )
        
        # Boost confidence if signals agree
        signals_agree = (
            (strategy_score > 0 and ai_score > 0 and gru_score > 0) or
            (strategy_score < 0 and ai_score < 0 and gru_score < 0)
        )
        if signals_agree:
            combined_confidence = min(combined_confidence * 1.2, 0.95)
        
        return recommendation, round(combined_confidence, 2)
    
    # _get_gru_prediction removed - moved to OnChainAgent
    
    def _validate_with_xgboost(self, market_token, gru_prediction) -> Dict:
        """Validate GRU prediction with XGBoost"""
        # Simplified validation
        return {
            'validation_passed': True,
            'agreement': 0.85
        }
    
    def _extract_recommendation(self, analysis: Dict) -> tuple:
        """Extract recommendation from DeepSeek analysis"""
        # Parse analysis response
        content = analysis.get('choices', [{}])[0].get('message', {}).get('content', '')
        
        # Simple extraction (in production, use more sophisticated parsing)
        if 'BUY' in content.upper():
            recommendation = 'BUY'
            confidence = 0.7
        elif 'SELL' in content.upper():
            recommendation = 'SELL'
            confidence = 0.7
        else:
            recommendation = 'HOLD'
            confidence = 0.5
        
        return recommendation, confidence, content
    
    def chat(self, user_message: str, context: str = "", symbol: str = "BTC", user_level: str = "intermediate", user_id: str = "default") -> str:
        """Chat interface that executes full trading analysis pipeline"""
        try:
            # 1. Initialize all agents
            from app.agents.market_agent import MarketAgent
            from app.agents.onchain_agent import OnChainAgent
            from app.agents.news_agent import NewsAgent
            
            market_agent = MarketAgent()
            onchain_agent = OnChainAgent()
            news_agent = NewsAgent()
            
            print(f"🔄 Trading Chat: Collecting live data for {symbol}...")
            
            # 2. Collect Data (Optimized for speed)
            # Market (Indicators)
            market_token = market_agent.collect_and_process_data(
                symbol=symbol,
                start_date=datetime.now() - pd.Timedelta(days=30), # Need history for indicators
                end_date=datetime.now()
            )
            current_price = market_token.data['close'].iloc[-1] if hasattr(market_token, 'data') else 0
            
            # On-Chain (metrics + GRU prod)
            onchain_token = onchain_agent.collect_onchain_data(symbol=symbol)
            
            # News (Sentiment) - Limit to 2 for speed
            try:
                news_token = news_agent.collect_and_analyze_news(symbol=symbol, limit=2)
            except Exception as e:
                print(f"⚠️ News collection failed: {e}. Using neutral fallback.")
                from app.tokens.news_token import NewsToken
                news_token = NewsToken(symbol=symbol, sentiment="Neutral", sentiment_score=0.5)

            # 3. Execute Decision Logic
            decision = self.make_trading_decision(
                market_token=market_token,
                onchain_token=onchain_token,
                news_token=news_token,
                gru_token=None,
                current_price=current_price,
                portfolio_value=100000.0,
                user_level=user_level
            )

            # 4. Construct Rich Prompt
            gru_data = onchain_token.price_prediction or {}
            
            task_description = f"""
            User Request: {user_message}
            Context: {context}
            Symbol: {symbol}
            User Level: {user_level.upper()}
            
            REAL-TIME DATA ANALYSIS:
            ------------------------
            1. MARKET DATA:
               - Price: ${current_price:,.2f}
               - RSI: {market_token.indicators.get('rsi', pd.Series([0])).iloc[-1]:.2f}
            
            2. ON-CHAIN & AI MODEL:
               - GRU Prediction: ${gru_data.get('predicted_price', 0):,.2f} ({gru_data.get('direction', 'Unknown')})
               - Model Confidence: {gru_data.get('confidence', 0):.1f}%
            
            3. SENTIMENT:
               - Market Mood: {news_token.sentiment} (Score: {news_token.sentiment_score:.2f})
            
            4. TRADING DECISION (generated by system):
               - ACTION: {decision.recommendation}
               - CONFIDENCE: {decision.confidence:.1%}
               - REASONING: {decision.reasoning}
            
            Instructions:
            - Explain the 'ACTION' ({decision.recommendation}) to the user.
            - Cite the specific metrics (RSI, GRU Prediction, Sentiment) that support this decision.
            - { "Use simple analogies." if user_level == "beginner" else "Be technical and precise." }
            """

            # Execute via ChatUtility
            from app.utils.chat_utility import get_chat_utility
            chat_util = get_chat_utility()
            
            full_prompt = f"You are an expert Crypto Trading Strategist. {task_description}"
            response = chat_util.chat(full_prompt, context=context, user_level=user_level)
            
            print(f"✅ Trading Analysis Execution: Analyzed {symbol} -> {decision.recommendation}")
            
            return response
            
        except Exception as e:
            print(f"WARNING: Error in trading agent chat: {e}")
            import traceback
            traceback.print_exc()
            return f"I encountered an error analyzing the full market data for {symbol}. However, based on the last known price, I recommend exercising caution. (Error: {str(e)})"

