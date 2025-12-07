"""Price Service for Frontend/Chat UI
Lightweight service for displaying live cryptocurrency prices
"""
from app.utils.coingecko_api import CoinGeckoAPI
from typing import Dict, List, Optional
from datetime import datetime
import time


class PriceService:
    """Service for fetching and formatting price data for UI display"""
    
    def __init__(self):
        self.api = CoinGeckoAPI()
        self._cache = {}
        self._cache_ttl = 60  # Cache for 60 seconds
    
    def get_live_prices(
        self,
        symbols: List[str] = ['BTC', 'ETH'],
        vs_currency: str = 'usd'
    ) -> Dict:
        """
        Get live prices formatted for UI display
        
        Args:
            symbols: List of cryptocurrency symbols
            vs_currency: Target currency
        
        Returns:
            Dictionary with formatted price data
        """
        cache_key = f"prices_{','.join(symbols)}_{vs_currency}"
        current_time = time.time()
        
        # Check cache
        if cache_key in self._cache:
            cached_data, cached_time = self._cache[cache_key]
            if current_time - cached_time < self._cache_ttl:
                return cached_data
        
        # Fetch from API
        prices = self.api.get_current_price(
            coin_ids=symbols,
            vs_currencies=vs_currency,
            include_market_cap=True,
            include_24hr_vol=True,
            include_24hr_change=True,
            include_last_updated_at=True
        )
        
        # Format for UI
        formatted = {
            'timestamp': datetime.now().isoformat(),
            'currency': vs_currency.upper(),
            'prices': {}
        }
        
        for coin_id, data in prices.items():
            if vs_currency in data:
                formatted['prices'][coin_id.upper()] = {
                    'price': data[vs_currency],
                    'price_formatted': f"${data[vs_currency]:,.2f}",
                    'change_24h': data.get(f'{vs_currency}_24h_change', 0),
                    'change_24h_formatted': f"{data.get(f'{vs_currency}_24h_change', 0):+.2f}%",
                    'market_cap': data.get(f'{vs_currency}_market_cap', 0),
                    'market_cap_formatted': f"${data.get(f'{vs_currency}_market_cap', 0):,.0f}",
                    'volume_24h': data.get(f'{vs_currency}_24h_vol', 0),
                    'volume_24h_formatted': f"${data.get(f'{vs_currency}_24h_vol', 0):,.0f}",
                    'last_updated': data.get('last_updated_at', 0)
                }
        
        # Cache result
        self._cache[cache_key] = (formatted, current_time)
        
        return formatted
    
    def get_market_overview(
        self,
        limit: int = 10,
        vs_currency: str = 'usd'
    ) -> Dict:
        """
        Get market overview for top cryptocurrencies
        
        Args:
            limit: Number of top coins to return
            vs_currency: Target currency
        
        Returns:
            Dictionary with market overview data
        """
        cache_key = f"market_overview_{limit}_{vs_currency}"
        current_time = time.time()
        
        # Check cache
        if cache_key in self._cache:
            cached_data, cached_time = self._cache[cache_key]
            if current_time - cached_time < self._cache_ttl:
                return cached_data
        
        # Fetch from API
        market_data = self.api.get_market_data(
            vs_currency=vs_currency,
            order='market_cap_desc',
            per_page=limit,
            price_change_percentage='1h,24h,7d'
        )
        
        # Format for UI
        formatted = {
            'timestamp': datetime.now().isoformat(),
            'currency': vs_currency.upper(),
            'coins': []
        }
        
        for coin in market_data:
            formatted['coins'].append({
                'id': coin['id'],
                'name': coin['name'],
                'symbol': coin['symbol'].upper(),
                'image': coin.get('image', ''),
                'current_price': coin['current_price'],
                'current_price_formatted': f"${coin['current_price']:,.2f}",
                'market_cap': coin['market_cap'],
                'market_cap_formatted': f"${coin['market_cap']:,.0f}",
                'rank': coin.get('market_cap_rank', 0),
                'market_cap_rank': coin.get('market_cap_rank', 0),
                'volume_24h': coin.get('total_volume', 0),
                'volume_24h_formatted': f"${coin.get('total_volume', 0):,.0f}",
                'change_1h': coin.get('price_change_percentage_1h_in_currency', 0),
                'change_1h_formatted': f"{coin.get('price_change_percentage_1h_in_currency', 0):+.2f}%",
                'change_24h': coin.get('price_change_percentage_24h_in_currency', 0),
                'change_24h_formatted': f"{coin.get('price_change_percentage_24h_in_currency', 0):+.2f}%",
                'change_7d': coin.get('price_change_percentage_7d_in_currency', 0),
                'change_7d_formatted': f"{coin.get('price_change_percentage_7d_in_currency', 0):+.2f}%",
                'high_24h': coin.get('high_24h', 0),
                'low_24h': coin.get('low_24h', 0),
            })
        
        # Cache result
        self._cache[cache_key] = (formatted, current_time)
        
        return formatted
    
    def get_price_summary(self, symbol: str, vs_currency: str = 'usd') -> Dict:
        """
        Get detailed price summary for a single cryptocurrency
        
        Args:
            symbol: Cryptocurrency symbol (BTC, ETH, etc.)
            vs_currency: Target currency
        
        Returns:
            Dictionary with detailed price information
        """
        cache_key = f"price_summary_{symbol}_{vs_currency}"
        current_time = time.time()
        
        # Check cache
        if cache_key in self._cache:
            cached_data, cached_time = self._cache[cache_key]
            if current_time - cached_time < self._cache_ttl:
                return cached_data
        
        # Get current price
        prices = self.api.get_current_price(
            coin_ids=[symbol],
            vs_currencies=vs_currency,
            include_market_cap=True,
            include_24hr_vol=True,
            include_24hr_change=True,
            include_last_updated_at=True
        )
        
        # Get coin info for additional data
        coin_info = self.api.get_coin_info(symbol)
        
        # Format for UI
        coin_id = list(prices.keys())[0] if prices else symbol.lower()
        price_data = prices.get(coin_id, {})
        
        formatted = {
            'timestamp': datetime.now().isoformat(),
            'symbol': symbol.upper(),
            'name': coin_info.get('name', symbol.upper()),
            'currency': vs_currency.upper(),
            'price': price_data.get(vs_currency, 0),
            'price_formatted': f"${price_data.get(vs_currency, 0):,.2f}",
            'change_24h': price_data.get(f'{vs_currency}_24h_change', 0),
            'change_24h_formatted': f"{price_data.get(f'{vs_currency}_24h_change', 0):+.2f}%",
            'market_cap': price_data.get(f'{vs_currency}_market_cap', 0),
            'market_cap_formatted': f"${price_data.get(f'{vs_currency}_market_cap', 0):,.0f}",
            'volume_24h': price_data.get(f'{vs_currency}_24h_vol', 0),
            'volume_24h_formatted': f"${price_data.get(f'{vs_currency}_24h_vol', 0):,.0f}",
            'last_updated': price_data.get('last_updated_at', 0),
        }
        
        # Add market data if available
        if 'market_data' in coin_info:
            market_data = coin_info['market_data']
            formatted.update({
                'high_24h': market_data.get('high_24h', {}).get(vs_currency, 0),
                'low_24h': market_data.get('low_24h', {}).get(vs_currency, 0),
                'ath': market_data.get('ath', {}).get(vs_currency, 0),
                'ath_date': market_data.get('ath_date', {}).get(vs_currency),
                'atl': market_data.get('atl', {}).get(vs_currency, 0),
                'atl_date': market_data.get('atl_date', {}).get(vs_currency),
            })
        
        # Cache result
        self._cache[cache_key] = (formatted, current_time)
        
        return formatted
    
    def format_price_for_chat(self, symbol: str, vs_currency: str = 'usd') -> str:
        """
        Format price information as a chat-friendly string
        
        Args:
            symbol: Cryptocurrency symbol
            vs_currency: Target currency
        
        Returns:
            Formatted string for chat display
        """
        summary = self.get_price_summary(symbol, vs_currency)
        
        change_emoji = "" if summary['change_24h'] >= 0 else "📉"
        
        message = f"""
 **{summary['name']} ({summary['symbol']})**

💵 Price: {summary['price_formatted']}
{change_emoji} 24h Change: {summary['change_24h_formatted']}
 Market Cap: {summary['market_cap_formatted']}
 24h Volume: {summary['volume_24h_formatted']}
"""
        
        if 'high_24h' in summary and 'low_24h' in summary:
            message += f" 24h High: ${summary['high_24h']:,.2f}\n"
            message += f"📉 24h Low: ${summary['low_24h']:,.2f}\n"
        
        return message.strip()

