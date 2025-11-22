"""LiveCoinWatch API client for market and on-chain data"""
import requests
import pandas as pd
from datetime import datetime
from typing import Dict, Optional, List
import time
import os
from dotenv import load_dotenv

load_dotenv()

class LiveCoinWatchClient:
    """Client for LiveCoinWatch API"""
    
    BASE_URL = "https://api.livecoinwatch.com"
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("LIVECOINWATCH_API_KEY", "")
        if not self.api_key:
            raise ValueError("LiveCoinWatch API key is required. Set LIVECOINWATCH_API_KEY in .env")
        
        self.headers = {
            'content-type': 'application/json',
            'x-api-key': self.api_key
        }
    
    def _make_request(self, endpoint: str, data: Dict = None) -> Dict:
        """Make API request to LiveCoinWatch"""
        url = f"{self.BASE_URL}{endpoint}"
        payload = data or {}
        
        try:
            response = requests.post(url, json=payload, headers=self.headers, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as e:
            if response.status_code == 429:
                print("⚠️ Rate limit exceeded, waiting 60 seconds...")
                time.sleep(60)
                return self._make_request(endpoint, data)
            else:
                print(f"❌ API Error: {e}")
                if hasattr(response, 'json'):
                    try:
                        error_data = response.json()
                        print(f"Error details: {error_data}")
                    except:
                        pass
                raise
        except Exception as e:
            print(f"❌ Request Error: {e}")
            raise
    
    def check_status(self) -> bool:
        """Check API status"""
        try:
            response = requests.post(
                f"{self.BASE_URL}/status",
                headers={'content-type': 'application/json'},
                timeout=10
            )
            return response.status_code == 200
        except:
            return False
    
    def get_credits(self) -> Dict:
        """Get API credits information"""
        return self._make_request("/credits")
    
    def get_coin_single(
        self,
        code: str,
        currency: str = "USD",
        meta: bool = True
    ) -> Dict:
        """Get current data for a single coin"""
        return self._make_request("/coins/single", {
            "currency": currency,
            "code": code,
            "meta": meta
        })
    
    def get_coin_history(
        self,
        code: str,
        start: int,
        end: int,
        currency: str = "USD",
        meta: bool = False
    ) -> Dict:
        """Get historical data for a coin"""
        return self._make_request("/coins/single/history", {
            "currency": currency,
            "code": code,
            "start": start,
            "end": end,
            "meta": meta
        })
    
    def get_coin_history_dataframe(
        self,
        code: str,
        start_date: datetime,
        end_date: datetime,
        currency: str = "USD"
    ) -> pd.DataFrame:
        """Get historical coin data as DataFrame"""
        start_ms = int(start_date.timestamp() * 1000)
        end_ms = int(end_date.timestamp() * 1000)
        
        # LiveCoinWatch may have rate limits, so we might need to chunk requests
        # For now, make single request (adjust if needed for large time ranges)
        data = self.get_coin_history(code, start_ms, end_ms, currency, meta=False)
        
        if 'history' not in data or not data['history']:
            return pd.DataFrame()
        
        # Convert to DataFrame
        history = data['history']
        df = pd.DataFrame(history)
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['date'], unit='ms')
        df.set_index('timestamp', inplace=True)
        
        # Rename columns for consistency
        df.rename(columns={
            'rate': 'close',
            'cap': 'market_cap'
        }, inplace=True)
        
        # Create OHLC structure (LiveCoinWatch only provides rate, so we'll use it for all)
        df['open'] = df['close']
        df['high'] = df['close']
        df['low'] = df['close']
        
        # Reorder columns
        df = df[['open', 'high', 'low', 'close', 'volume', 'market_cap']]
        
        return df
    
    def get_overview(self, currency: str = "USD") -> Dict:
        """Get market overview"""
        return self._make_request("/overview", {
            "currency": currency
        })
    
    def get_overview_history(
        self,
        start: int,
        end: int,
        currency: str = "USD"
    ) -> List[Dict]:
        """Get historical market overview"""
        return self._make_request("/overview/history", {
            "currency": currency,
            "start": start,
            "end": end
        })

