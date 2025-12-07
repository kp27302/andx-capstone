"""Live price fetching and Redis storage service"""
import asyncio
import redis
import json
from datetime import datetime, timedelta
from typing import Dict, Optional, List
import os
from dotenv import load_dotenv
from app.utils.livecoinwatch_client import LiveCoinWatchClient
from app.utils.cache import cache_manager

load_dotenv()

class LivePriceService:
    """Service for fetching and storing live prices in Redis"""
    
    def __init__(self):
        self.client = LiveCoinWatchClient()
        self.redis_client = cache_manager.redis_client if cache_manager.redis_available else None
        self.price_ttl = 60  # 1 minute TTL for live prices
        self.stats_ttl = 300  # 5 minutes TTL for stats
        
    async def fetch_live_price(self, symbol: str) -> Dict:
        """Fetch live price for a symbol"""
        try:
            # Get current price from API
            data = self.client.get_coin_single(symbol, currency="USD", meta=True)
            
            price_data = {
                'symbol': symbol,
                'price': data.get('rate', 0),
                'market_cap': data.get('cap', 0),
                'volume': data.get('volume', 0),
                'change_24h': data.get('delta', {}).get('day', 0),
                'change_7d': data.get('delta', {}).get('week', 0),
                'change_30d': data.get('delta', {}).get('month', 0),
                'all_time_high': data.get('allTimeHighUSD', 0),
                'circulating_supply': data.get('circulatingSupply', 0),
                'timestamp': datetime.now().isoformat()
            }
            
            # Store in Redis
            if self.redis_client:
                try:
                    key = f"live_price:{symbol}"
                    self.redis_client.setex(
                        key,
                        self.price_ttl,
                        json.dumps(price_data)
                    )
                except Exception as e:
                    print(f"WARNING: Redis store error: {e}")
            
            return price_data
            
        except Exception as e:
            print(f"ERROR: Error fetching live price for {symbol}: {e}")
            # Return cached price if available
            return self.get_cached_price(symbol) or {
                'symbol': symbol,
                'price': 0,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def get_cached_price(self, symbol: str) -> Optional[Dict]:
        """Get cached price from Redis"""
        if not self.redis_client:
            return None
        
        try:
            key = f"live_price:{symbol}"
            cached = self.redis_client.get(key)
            if cached:
                return json.loads(cached.decode('utf-8'))
        except Exception as e:
            print(f"WARNING: Redis get error: {e}")
        
        return None
    
    async def fetch_multiple_prices(self, symbols: List[str]) -> Dict[str, Dict]:
        """Fetch live prices for multiple symbols"""
        results = {}
        for symbol in symbols:
            results[symbol] = await self.fetch_live_price(symbol)
            # Small delay to avoid rate limits
            await asyncio.sleep(0.5)
        return results
    
    async def store_price_history(self, symbol: str, price_data: Dict):
        """Store price history in Redis (last 24 hours)"""
        if not self.redis_client:
            return
        
        try:
            key = f"price_history:{symbol}"
            timestamp = datetime.now().isoformat()
            
            # Get existing history
            existing = self.redis_client.get(key)
            history = json.loads(existing.decode('utf-8')) if existing else []
            
            # Add new entry
            history.append({
                'price': price_data['price'],
                'timestamp': timestamp
            })
            
            # Keep only last 24 hours (1440 minutes = 24h * 60min)
            if len(history) > 1440:
                history = history[-1440:]
            
            # Store back
            self.redis_client.setex(
                key,
                86400,  # 24 hours TTL
                json.dumps(history)
            )
        except Exception as e:
            print(f"WARNING: Error storing price history: {e}")
    
    async def get_price_history(self, symbol: str, hours: int = 24) -> List[Dict]:
        """Get price history for a symbol"""
        if not self.redis_client:
            return []
        
        try:
            key = f"price_history:{symbol}"
            cached = self.redis_client.get(key)
            if cached:
                history = json.loads(cached.decode('utf-8'))
                # Filter by hours
                cutoff = datetime.now() - timedelta(hours=hours)
                return [
                    h for h in history
                    if datetime.fromisoformat(h['timestamp']) >= cutoff
                ]
        except Exception as e:
            print(f"WARNING: Error getting price history: {e}")
        
        return []
    
    async def update_live_prices_continuously(self, symbols: List[str], interval: int = 60):
        """Continuously update live prices (run as background task)"""
        while True:
            try:
                print(f"🔄 Updating live prices for {symbols}...")
                prices = await self.fetch_multiple_prices(symbols)
                
                # Store history for each symbol
                for symbol, price_data in prices.items():
                    await self.store_price_history(symbol, price_data)
                
                print(f" Updated {len(prices)} prices")
                
            except Exception as e:
                print(f"ERROR: Error in continuous price update: {e}")
            
            await asyncio.sleep(interval)
    
    def get_live_stats(self, symbol: str) -> Dict:
        """Get comprehensive live stats for a symbol"""
        price_data = self.get_cached_price(symbol)
        if not price_data:
            return {}
        
        history = asyncio.run(self.get_price_history(symbol, hours=24))
        
        return {
            'current': price_data,
            'history_24h': history,
            'price_change_24h': price_data.get('change_24h', 0),
            'volume_24h': price_data.get('volume', 0),
            'market_cap': price_data.get('market_cap', 0)
        }

# Global instance
live_price_service = LivePriceService()

