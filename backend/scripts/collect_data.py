"""Script to collect historical data"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents.market_agent import MarketAgent
from app.agents.onchain_agent import OnChainAgent
from app.agents.news_agent import NewsAgent
from app.config.data_config import DataConfig

def main():
    """Collect data for BTC and ETH"""
    symbols = ['BTC', 'ETH']
    
    market_agent = MarketAgent()
    onchain_agent = OnChainAgent()
    news_agent = NewsAgent()
    
    print("=" * 60)
    print("Data Collection Script")
    print("=" * 60)
    DataConfig.print_split_summary()
    print()
    
    for symbol in symbols:
        print(f"\n📊 Collecting data for {symbol}...")
        
        try:
            # Market data
            print(f"  → Market data...")
            market_token = market_agent.collect_and_process_data(symbol)
            print(f"    ✅ Collected {len(market_token.data)} data points")
            
            # On-chain data
            print(f"  → On-chain data...")
            onchain_token = onchain_agent.collect_onchain_data(symbol)
            print(f"    ✅ Collected {len(onchain_token.data)} data points")
            
            # News data
            print(f"  → News sentiment...")
            news_token = news_agent.collect_and_analyze_news(symbol)
            print(f"    ✅ Collected {news_token.total_articles} articles")
            
        except Exception as e:
            print(f"    ❌ Error collecting data for {symbol}: {e}")
    
    print("\n✅ Data collection complete!")

if __name__ == "__main__":
    main()

