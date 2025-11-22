"""OnChain Agent - Collects on-chain analytics"""
from crewai import Agent
from app.config.agent_config import llm
from app.utils.livecoinwatch_client import LiveCoinWatchClient
from app.utils.cache import cache_manager
from app.utils.monitoring import monitor
from app.tokens.onchain_token import OnChainAgentToken
import pandas as pd
from datetime import datetime
from app.config.data_config import DataConfig

class OnChainAgent:
    """On-chain analytics collection agent"""
    
    def __init__(self):
        self.agent = Agent(
            role='On-Chain Analytics Specialist',
            goal='Gather comprehensive on-chain analytics and supply metrics',
            backstory="""You are an expert blockchain analyst specializing in on-chain metrics.
            You collect supply data, market cap information, and compute derived metrics that
            help predict price movements based on blockchain fundamentals.""",
            llm=llm,
            verbose=True,
            allow_delegation=True
        )
        self.client = LiveCoinWatchClient()
        self.cache_prefix = 'onchain_data'
    
    @monitor.track_performance('onchain_agent_collect')
    def collect_onchain_data(
        self,
        symbol: str,
        start_date: datetime = None,
        end_date: datetime = None
    ) -> OnChainAgentToken:
        """Collect on-chain data"""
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
        # Skip cache reconstruction - to_dict() doesn't preserve all data needed
        # if cached:
        #     return OnChainAgentToken(**cached)
        
        print(f"⛓️ Fetching on-chain data for {symbol} from {start_date.date()} to {end_date.date()}")
        
        # Fetch historical data (includes market cap which is on-chain related)
        df = self.client.get_coin_history_dataframe(symbol, start_date, end_date)
        
        if df.empty:
            raise ValueError(f"No on-chain data available for {symbol}")
        
        # Compute on-chain metrics
        metrics = self._compute_metrics(df, symbol)
        
        # Create token
        token = OnChainAgentToken(
            symbol=symbol,
            data=df,
            metrics=metrics
        )
        
        # Cache result
        cache_manager.set(cache_key, token.to_dict(), ttl=600)
        
        return token
    
    def _compute_metrics(self, df: pd.DataFrame, symbol: str) -> dict:
        """Compute derived on-chain metrics"""
        metrics = {}
        
        if 'market_cap' in df.columns:
            metrics['current_market_cap'] = float(df['market_cap'].iloc[-1])
            metrics['avg_market_cap'] = float(df['market_cap'].mean())
            metrics['market_cap_volatility'] = float(df['market_cap'].std())
        
        if 'volume' in df.columns:
            metrics['volume_trend'] = float(df['volume'].pct_change().mean())
            metrics['volume_volatility'] = float(df['volume'].std())
        
        # Get current coin info for supply metrics
        try:
            coin_info = self.client.get_coin_single(symbol, meta=True)
            if 'circulatingSupply' in coin_info:
                metrics['circulating_supply'] = coin_info['circulatingSupply']
            if 'totalSupply' in coin_info and coin_info['totalSupply']:
                metrics['total_supply'] = coin_info['totalSupply']
            if 'maxSupply' in coin_info and coin_info['maxSupply']:
                metrics['max_supply'] = coin_info['maxSupply']
        except:
            pass
        
        return metrics

