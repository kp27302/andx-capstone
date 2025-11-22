"""Market Agent - Collects market data and computes technical indicators"""
from crewai import Agent, Task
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
            allow_delegation=True
        )
        self.client = LiveCoinWatchClient()
        self.validator = DataValidator()
        self.cache_prefix = 'market_data'
    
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
        cached = cache_manager.get(cache_key)
        # Skip cache reconstruction for now - to_dict() doesn't preserve all data needed
        # if cached:
        #     return MarketAgentToken(**cached)
        
        # Fetch data
        print(f"📊 Fetching market data for {symbol} from {start_date.date()} to {end_date.date()}")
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
            # Calculate volume SMA manually
            indicators['volume_sma'] = df['volume'].rolling(window=20).mean()
        
        return indicators

