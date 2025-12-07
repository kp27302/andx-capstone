"""CoinGecko API integration for live cryptocurrency price data
API: https://api.coingecko.com/api/v3
"""
import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Union
import time


class CoinGeckoAPI:
    """Client for fetching cryptocurrency data from CoinGecko API"""
    
    BASE_URL = "https://api.coingecko.com/api/v3"
    
    # Coin IDs mapping
    COIN_IDS = {
        'BTC': 'bitcoin',
        'ETH': 'ethereum',
        'BNB': 'binancecoin',
        'SOL': 'solana',
        'ADA': 'cardano',
        'XRP': 'ripple',
        'DOGE': 'dogecoin',
        'DOT': 'polkadot',
        'MATIC': 'matic-network',
        'AVAX': 'avalanche-2',
        'LINK': 'chainlink',
        'UNI': 'uniswap',
        'LTC': 'litecoin',
        'ATOM': 'cosmos',
        'ETC': 'ethereum-classic',
    }
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize CoinGecko API client
        
        Args:
            api_key: Optional API key for Pro API (higher rate limits)
        """
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Xore-Crypto-Predictor/1.0',
            'Accept': 'application/json'
        })
        if api_key:
            self.session.headers.update({
                'x-cg-pro-api-key': api_key
            })
    
    def ping(self) -> bool:
        """
        Check API server status
        
        Returns:
            True if API is accessible, False otherwise
        """
        try:
            response = self.session.get(f"{self.BASE_URL}/ping", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def get_current_price(
        self,
        coin_ids: Union[str, List[str]],
        vs_currencies: Union[str, List[str]] = 'usd',
        include_market_cap: bool = False,
        include_24hr_vol: bool = False,
        include_24hr_change: bool = False,
        include_last_updated_at: bool = False
    ) -> Dict:
        """
        Get the current price of cryptocurrencies
        
        Args:
            coin_ids: Coin ID(s) - can be symbol (BTC, ETH) or CoinGecko ID (bitcoin, ethereum)
            vs_currencies: Target currency/currencies (usd, eur, btc, etc.)
            include_market_cap: Include market cap data
            include_24hr_vol: Include 24h volume data
            include_24hr_change: Include 24h price change
            include_last_updated_at: Include last updated timestamp
        
        Returns:
            Dictionary with price data
        """
        # Convert symbols to CoinGecko IDs if needed
        if isinstance(coin_ids, str):
            coin_ids = [coin_ids]
        
        processed_ids = []
        for coin_id in coin_ids:
            if coin_id.upper() in self.COIN_IDS:
                processed_ids.append(self.COIN_IDS[coin_id.upper()])
            else:
                processed_ids.append(coin_id.lower())
        
        if isinstance(vs_currencies, str):
            vs_currencies = [vs_currencies]
        
        params = {
            'ids': ','.join(processed_ids),
            'vs_currencies': ','.join(vs_currencies),
            'include_market_cap': str(include_market_cap).lower(),
            'include_24hr_vol': str(include_24hr_vol).lower(),
            'include_24hr_change': str(include_24hr_change).lower(),
            'include_last_updated_at': str(include_last_updated_at).lower()
        }
        
        try:
            response = self.session.get(
                f"{self.BASE_URL}/simple/price",
                params=params,
                timeout=10
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching current price: {e}")
            return {}
    
    def get_market_data(
        self,
        vs_currency: str = 'usd',
        coin_ids: Optional[Union[str, List[str]]] = None,
        order: str = 'market_cap_desc',
        per_page: int = 100,
        page: int = 1,
        sparkline: bool = False,
        price_change_percentage: Optional[str] = None
    ) -> List[Dict]:
        """
        Get market data for cryptocurrencies
        
        Args:
            vs_currency: Target currency (usd, eur, etc.)
            coin_ids: Optional list of coin IDs to filter
            order: Sort order (market_cap_desc, volume_desc, etc.)
            per_page: Results per page (1-250)
            page: Page number
            sparkline: Include 7-day sparkline data
            price_change_percentage: Include price change % (1h,24h,7d,14d,30d,200d,1y)
        
        Returns:
            List of market data dictionaries
        """
        params = {
            'vs_currency': vs_currency,
            'order': order,
            'per_page': min(per_page, 250),
            'page': page,
            'sparkline': str(sparkline).lower()
        }
        
        if coin_ids:
            if isinstance(coin_ids, str):
                coin_ids = [coin_ids]
            # Convert symbols to CoinGecko IDs
            processed_ids = []
            for coin_id in coin_ids:
                if coin_id.upper() in self.COIN_IDS:
                    processed_ids.append(self.COIN_IDS[coin_id.upper()])
                else:
                    processed_ids.append(coin_id.lower())
            params['ids'] = ','.join(processed_ids)
        
        if price_change_percentage:
            params['price_change_percentage'] = price_change_percentage
        
        try:
            response = self.session.get(
                f"{self.BASE_URL}/coins/markets",
                params=params,
                timeout=10
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching market data: {e}")
            return []
    
    def get_historical_market_chart(
        self,
        coin_id: str,
        vs_currency: str = 'usd',
        days: Union[int, str] = 30,
        interval: Optional[str] = None
    ) -> Dict:
        """
        Get historical market data (price, market cap, volume)
        
        Args:
            coin_id: Coin ID (bitcoin, ethereum) or symbol (BTC, ETH)
            vs_currency: Target currency
            days: Number of days (1, 7, 14, 30, 90, 180, 365, max) or integer
            interval: Optional 'daily' for daily candles (paid plans only)
        
        Returns:
            Dictionary with prices, market_caps, and total_volumes arrays
        """
        # Convert symbol to CoinGecko ID if needed
        if coin_id.upper() in self.COIN_IDS:
            coin_id = self.COIN_IDS[coin_id.upper()]
        else:
            coin_id = coin_id.lower()
        
        params = {
            'vs_currency': vs_currency,
            'days': str(days)
        }
        
        if interval:
            params['interval'] = interval
        
        try:
            response = self.session.get(
                f"{self.BASE_URL}/coins/{coin_id}/market_chart",
                params=params,
                timeout=30
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching historical market chart: {e}")
            return {}
    
    def get_historical_market_chart_range(
        self,
        coin_id: str,
        from_timestamp: Union[int, datetime],
        to_timestamp: Union[int, datetime],
        vs_currency: str = 'usd'
    ) -> Dict:
        """
        Get historical market data within a timestamp range
        
        Args:
            coin_id: Coin ID (bitcoin, ethereum) or symbol (BTC, ETH)
            vs_currency: Target currency
            from_timestamp: Start timestamp (UNIX timestamp or datetime)
            to_timestamp: End timestamp (UNIX timestamp or datetime)
        
        Returns:
            Dictionary with prices, market_caps, and total_volumes arrays
        """
        # Convert symbol to CoinGecko ID if needed
        if coin_id.upper() in self.COIN_IDS:
            coin_id = self.COIN_IDS[coin_id.upper()]
        else:
            coin_id = coin_id.lower()
        
        # Convert datetime to timestamp if needed
        if isinstance(from_timestamp, datetime):
            from_timestamp = int(from_timestamp.timestamp())
        if isinstance(to_timestamp, datetime):
            to_timestamp = int(to_timestamp.timestamp())
        
        params = {
            'vs_currency': vs_currency,
            'from': str(from_timestamp),
            'to': str(to_timestamp)
        }
        
        try:
            response = self.session.get(
                f"{self.BASE_URL}/coins/{coin_id}/market_chart/range",
                params=params,
                timeout=30
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching historical market chart range: {e}")
            return {}
    
    def get_historical_market_chart_as_dataframe(
        self,
        coin_id: str,
        from_date: datetime,
        to_date: datetime,
        vs_currency: str = 'usd'
    ) -> pd.DataFrame:
        """
        Get historical market data as a pandas DataFrame
        
        Args:
            coin_id: Coin ID or symbol
            vs_currency: Target currency
            from_date: Start date
            to_date: End date
        
        Returns:
            DataFrame with columns: timestamp, price, market_cap, volume_24h
        """
        data = self.get_historical_market_chart_range(
            coin_id, from_date, to_date, vs_currency
        )
        
        if not data or 'prices' not in data:
            return pd.DataFrame()
        
        # Convert to DataFrame
        prices_df = pd.DataFrame(data['prices'], columns=['timestamp', 'price'])
        prices_df['timestamp'] = pd.to_datetime(prices_df['timestamp'], unit='ms')
        prices_df = prices_df.set_index('timestamp')
        
        if 'market_caps' in data and data['market_caps']:
            market_caps_df = pd.DataFrame(data['market_caps'], columns=['timestamp', 'market_cap'])
            market_caps_df['timestamp'] = pd.to_datetime(market_caps_df['timestamp'], unit='ms')
            market_caps_df = market_caps_df.set_index('timestamp')
            prices_df = prices_df.join(market_caps_df, how='outer')
        
        if 'total_volumes' in data and data['total_volumes']:
            volumes_df = pd.DataFrame(data['total_volumes'], columns=['timestamp', 'volume_24h'])
            volumes_df['timestamp'] = pd.to_datetime(volumes_df['timestamp'], unit='ms')
            volumes_df = volumes_df.set_index('timestamp')
            prices_df = prices_df.join(volumes_df, how='outer')
        
        # Sort by timestamp
        prices_df = prices_df.sort_index()
        
        # Filter by date range
        mask = (prices_df.index >= from_date) & (prices_df.index <= to_date)
        prices_df = prices_df[mask]
        
        return prices_df
    
    def get_coin_info(self, coin_id: str) -> Dict:
        """
        Get detailed information about a coin
        
        Args:
            coin_id: Coin ID or symbol
        
        Returns:
            Dictionary with coin information
        """
        # Convert symbol to CoinGecko ID if needed
        if coin_id.upper() in self.COIN_IDS:
            coin_id = self.COIN_IDS[coin_id.upper()]
        else:
            coin_id = coin_id.lower()
        
        try:
            response = self.session.get(
                f"{self.BASE_URL}/coins/{coin_id}",
                params={
                    'localization': 'false',
                    'tickers': 'false',
                    'market_data': 'true',
                    'community_data': 'false',
                    'developer_data': 'false',
                    'sparkline': 'false'
                },
                timeout=10
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching coin info: {e}")
            return {}
    
    def get_ohlc(
        self,
        coin_id: str,
        vs_currency: str = 'usd',
        days: Union[int, str] = 30
    ) -> List[List[float]]:
        """
        Get OHLC (Open, High, Low, Close) data
        
        Args:
            coin_id: Coin ID or symbol
            vs_currency: Target currency
            days: Number of days (1/7/14/30/90/180/365/max)
        
        Returns:
            List of [timestamp, open, high, low, close] arrays
        """
        # Convert symbol to CoinGecko ID if needed
        if coin_id.upper() in self.COIN_IDS:
            coin_id = self.COIN_IDS[coin_id.upper()]
        else:
            coin_id = coin_id.lower()
        
        params = {
            'vs_currency': vs_currency,
            'days': str(days)
        }
        
        try:
            response = self.session.get(
                f"{self.BASE_URL}/coins/{coin_id}/ohlc",
                params=params,
                timeout=10
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching OHLC data: {e}")
            return []

