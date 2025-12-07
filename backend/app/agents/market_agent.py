"""Market Agent - Collects market data and computes technical indicators"""
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI
import pandas as pd
import numpy as np
from typing import Dict, Optional
from datetime import datetime, timedelta
import ta
from app.config.data_config import DataConfig
from app.config.agent_config import llm
from app.utils.livecoinwatch_client import LiveCoinWatchClient
from app.utils.cache import cache_manager
from app.utils.data_validator import DataValidator
from app.utils.monitoring import monitor
from app.tokens.market_token import MarketAgentToken

class MarketAgent:
    """Market data collection and technical indicator computation agent"""
    
    def __init__(self):
        self.agent = Agent(
            role='Market Data Analyst',
            goal='Collect comprehensive market data with technical indicators for cryptocurrency trading',
            backstory="""You are an expert market data analyst specializing in cryptocurrency markets.
            You collect price data, compute technical indicators, and ensure data quality through
            preprocessing and validation. You apply winsorization for heavy tail control and rolling
            z-score normalization for stability.""",
            llm=llm,
            verbose=True,
            allow_delegation=True,
            memory=True
        )
        self.client = LiveCoinWatchClient()
        self.validator = DataValidator()
        self.cache_prefix = 'market_data'
    
    def get_live_price(self, symbol: str) -> Dict:
        """Get real-time current price for a symbol"""
        try:
            data = self.client.get_coin_single(symbol)
            return {
                'price': data.get('rate', 0),
                'volume': data.get('volume', 0),
                'market_cap': data.get('cap', 0),
                'delta_24h': data.get('delta', {}).get('day', 0),
                'timestamp': datetime.now()
            }
        except Exception as e:
            print(f"⚠️  Could not fetch live price: {e}")
            return None
    
    @monitor.track_performance('market_agent_collect')
    def collect_and_process_data(
        self,
        symbol: str,
        start_date: datetime = None,
        end_date: datetime = None
    ) -> MarketAgentToken:
        """Collect market data and compute indicators"""
        # Use default date range if not provided
        if start_date is None:
            start_date = DataConfig.DATA_START_DATE
        if end_date is None:
            end_date = DataConfig.DATA_END_DATE
        
        # Check cache
        cache_key = cache_manager.cache_key(
            self.cache_prefix,
            symbol,
            start_date.isoformat(),
            end_date.isoformat()
        )
        
        # Fetch LIVE current price first
        live_price_data = self.get_live_price(symbol)
        if live_price_data:
            print(f"💰 LIVE Price: ${live_price_data['price']:,.2f} (24h: {live_price_data['delta_24h']:+.2f}%)")
        
        # Fetch historical data for technical indicators
        print(f"📊 Fetching historical data for {symbol} from {start_date.date()} to {end_date.date()}")
        df = self.client.get_coin_history_dataframe(symbol, start_date, end_date)
        
        if df.empty:
            raise ValueError(f"No data available for {symbol} in the specified date range")
        
        # Validate data
        validation_result = self.validator.validate_market_data(df)
        
        # Clean data if needed
        if not validation_result['valid']:
            df, cleaning_actions = self.validator.clean_data(df, validation_result)
            print(f"🧹 Data cleaning applied: {', '.join(cleaning_actions)}")
        
        # Apply preprocessing
        preprocessing_applied = []
        df = self._apply_winsorization(df)
        preprocessing_applied.append('winsorization')
        
        df = self._apply_rolling_zscore(df)
        preprocessing_applied.append('rolling_zscore_normalization')
        
        # Compute technical indicators
        indicators = self._compute_indicators(df)
        
        # Create token
        token = MarketAgentToken(
            symbol=symbol,
            data=df,
            indicators=indicators,
            preprocessing_applied=preprocessing_applied,
            validation_result=validation_result
        )
        
        # Cache result
        cache_manager.set(cache_key, token.to_dict(), ttl=300)
        
        return token
    
    def chat(self, user_message: str, context: str = "", symbol: str = "BTC", user_level: str = "intermediate", user_id: str = "default") -> str:
        """Interactive chat about market data and indicators"""
        try:
            # Get LIVE current price
            live_data = self.get_live_price(symbol)
            
            # Collect data with indicators (last 30 days)
            token = self.collect_and_process_data(
                symbol=symbol,
                start_date=datetime.now() - timedelta(days=30),
                end_date=datetime.now()
            )
            
            # Get current indicator values
            current_rsi = token.indicators['rsi'].iloc[-1] if 'rsi' in token.indicators else None
            current_macd = token.indicators['macd'].iloc[-1] if 'macd' in token.indicators else None
            
            # Get backtest signal (addressing user request)
            from app.tools.backtest_tool import get_trading_signal
            import json
            backtest_signal_json = get_trading_signal(symbol, "24h")
            backtest_data = json.loads(backtest_signal_json)
            
            # Construct prompt with data
            task_description = f"""
            User Request: {user_message}
            Symbol: {symbol}
            User Level: {user_level.upper()}
            
            Market Data:
            - Current Price: ${live_data.get('price', 0):,.2f}
            - 24h Change: {live_data.get('change_24h', 0):.2f}%
            - RSI (14): {current_rsi:.2f} if current_rsi else 'N/A'
            - MACD: {current_macd:.2f} if current_macd else 'N/A'
            
            Backtest Signal (Team 4 Algorithm):
            - Signal: {backtest_data.get('signal', 'HOLD')}
            - Confidence: {backtest_data.get('confidence', 'low')}
            - Best Strategy: {backtest_data.get('best_strategy', 'N/A')}
            
            Instructions:
            - Analyze the market data provided.
            - Explain what the indicators (RSI, MACD) suggest.
            - Reference the backtest signal as a supporting data point.
            - Provide a clear outlook (Bullish/Bearish/Neutral).
            - { "Use simple analogies." if user_level == "beginner" else "Be technical and precise." }
            """

            # Execute via ChatUtility
            from app.utils.chat_utility import get_chat_utility
            chat_util = get_chat_utility()
            
            full_prompt = f"You are an expert Crypto Market Analyst. {task_description}"
            
            response_text = ""
            try:
                # Pass context if available
                response_text = chat_util.chat(full_prompt, context=context, user_level=user_level)
            except Exception as llm_error:
                print(f"⚠️ LLM Error in MarketAgent: {llm_error}. Using fallback.")
                # Fallback to stats block below
            
            # --- Robustness Check: Ensure Data Summary is present ---
            # If the LLM didn't return a robust answer (or error'd), force the stats output
            required_phrases = ["Price", "RSI", "Signal"]
            if not response_text or len(response_text) < 50 or not any(p in response_text for p in required_phrases):
                
                rsi_val = f"{current_rsi:.2f}" if current_rsi else "N/A"
                macd_val = f"{current_macd:.2f}" if current_macd else "N/A"
                
                stats_block = (
                    f"\n\n**Market Snapshot:**\n"
                    f"**Price:** ${live_data.get('price', 0):,.2f} ({live_data.get('delta_24h', 0):+.2f}%)\n"
                    f"**Indicators:** RSI: {rsi_val} | MACD: {macd_val}\n"
                    f"**Signal:** {backtest_data.get('signal', 'HOLD')} ({backtest_data.get('best_strategy', 'N/A')})"
                )
                
                if not response_text:
                    response_text = f"I encountered an issue generating the full narrative analysis, but here is the technical data for {symbol}:\n" + stats_block
                else:
                    # Append to partial/bad response
                    response_text += stats_block
            
            # Internal logging only
            print(f"Market Analysis Execution: Analyzed {symbol} at ${live_data.get('price', 0)}")
            
            return response_text
            
        except Exception as e:
            print(f"⚠️  Error in chat: {e}")
            import traceback
            traceback.print_exc()
            # Even in catastrophic error, try to return live price if we have it
            try:
                if 'live_data' in locals() and live_data:
                     return f"I'm having trouble analyzing {symbol} fully, but the current price is ${live_data.get('price', 0):,.2f}. Error: {str(e)}"
            except:
                pass
            return f"I'm having trouble analyzing {symbol} right now. Error: {str(e)}"
    
    def _apply_winsorization(self, df: pd.DataFrame, percentile: float = 0.01) -> pd.DataFrame:
        """Apply winsorization to control heavy tails"""
        df_processed = df.copy()
        
        for col in ['close', 'high', 'low', 'open', 'volume']:
            if col in df_processed.columns:
                lower = df_processed[col].quantile(percentile)
                upper = df_processed[col].quantile(1 - percentile)
                df_processed[col] = df_processed[col].clip(lower, upper)
        
        return df_processed
    
    def _apply_rolling_zscore(self, df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """Apply rolling z-score normalization for stability"""
        df_processed = df.copy()
        
        for col in ['close', 'volume']:
            if col in df_processed.columns:
                rolling_mean = df_processed[col].rolling(window=window).mean()
                rolling_std = df_processed[col].rolling(window=window).std()
                df_processed[f'{col}_zscore'] = (df_processed[col] - rolling_mean) / rolling_std
        
        return df_processed
    
    def _compute_indicators(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Compute technical indicators"""
        indicators = {}
        
        # Moving averages
        indicators['sma_20'] = ta.trend.SMAIndicator(df['close'], window=20).sma_indicator()
        indicators['sma_50'] = ta.trend.SMAIndicator(df['close'], window=50).sma_indicator()
        indicators['sma_200'] = ta.trend.SMAIndicator(df['close'], window=200).sma_indicator()
        
        # RSI
        indicators['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
        
        # MACD
        macd = ta.trend.MACD(df['close'])
        indicators['macd'] = macd.macd()
        indicators['macd_signal'] = macd.macd_signal()
        indicators['macd_diff'] = macd.macd_diff()
        
        # Bollinger Bands
        bb = ta.volatility.BollingerBands(df['close'], window=20)
        indicators['bb_high'] = bb.bollinger_hband()
        indicators['bb_low'] = bb.bollinger_lband()
        indicators['bb_mid'] = bb.bollinger_mavg()
        
        # ATR
        if all(col in df.columns for col in ['high', 'low', 'close']):
            indicators['atr'] = ta.volatility.AverageTrueRange(
                df['high'], df['low'], df['close']
            ).average_true_range()
        
        # Volume indicators
        if 'volume' in df.columns:
            indicators['volume_sma'] = df['volume'].rolling(window=20).mean()
        
        return indicators
