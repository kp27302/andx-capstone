"""Unified Data Clients Module.

Consolidates:
- AnkrClient (On-chain data)
- CoinGeckoAPI (Price/Market data)
- FearGreedIndexAPI (Sentiment data)
- LiveCoinWatchClient (Price/Market data)
"""
import requests
import pandas as pd
import numpy as np
import os
import time
import json
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Union
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# Ankr Client
# =============================================================================

class AnkrClient:
    """Client for Ankr RPC endpoints providing real on-chain data."""
    
    BTC_RPC = "https://rpc.ankr.com/btc"
    ETH_RPC = "https://rpc.ankr.com/eth"
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv(
            "ANKR_API_KEY", 
            "c84dd4e811bda5c5cc2569a3dfd07d1925285b7d1d050a757a48dcc2b8c10a5e"
        )
        self.btc_url = f"{self.BTC_RPC}/{self.api_key}"
        self.eth_url = f"{self.ETH_RPC}/{self.api_key}"
    
    def _make_btc_request(self, method: str, params: list = None) -> Dict:
        payload = {"jsonrpc": "1.0", "id": "ankr", "method": method, "params": params or []}
        try:
            response = requests.post(self.btc_url, json=payload, headers={"Content-Type": "application/json"}, timeout=30)
            response.raise_for_status()
            data = response.json()
            if "error" in data and data["error"]: return {"error": data["error"]}
            return data.get("result", {})
        except Exception as e:
            return {"error": str(e)}
    
    def _make_eth_request(self, method: str, params: list = None) -> Dict:
        payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}
        try:
            response = requests.post(self.eth_url, json=payload, headers={"Content-Type": "application/json"}, timeout=30)
            response.raise_for_status()
            data = response.json()
            if "error" in data: return {"error": data["error"]}
            return data.get("result", {})
        except Exception as e:
            return {"error": str(e)}

    def get_btc_onchain_metrics(self) -> Dict:
        """Get comprehensive BTC on-chain metrics."""
        metrics = {"asset": "BTC", "timestamp": datetime.now().isoformat()}
        
        # Hash rate
        res = self._make_btc_request("getnetworkhashps", [120])
        if isinstance(res, (int, float)):
            metrics["hash_rate_eh_s"] = round(res / 1e18, 2)
        else:
            metrics["hash_rate_eh_s"] = None
        
        # Blockchain info
        res = self._make_btc_request("getblockchaininfo")
        if isinstance(res, dict) and "error" not in res:
            metrics.update({
                "chain": res.get("chain"),
                "verification_progress": res.get("verificationprogress"),
                "block_height": res.get("blocks"),
                "difficulty": res.get("difficulty"),
                "difficulty_t": round(res.get("difficulty", 0) / 1e12, 2)
            })
            
        # Network info
        res = self._make_btc_request("getnetworkinfo")
        if isinstance(res, dict) and "error" not in res:
            metrics["connections"] = res.get("connections")
            
        # Mempool info
        res = self._make_btc_request("getmempoolinfo")
        if isinstance(res, dict) and "error" not in res:
            metrics["mempool_size"] = res.get("size")
        
        return metrics

    def get_eth_onchain_metrics(self) -> Dict:
        """Get comprehensive ETH on-chain metrics."""
        metrics = {"asset": "ETH", "timestamp": datetime.now().isoformat()}
        
        # Block number
        res = self._make_eth_request("eth_blockNumber")
        if isinstance(res, str) and res.startswith("0x"):
            metrics["block_height"] = int(res, 16)
            
        # Gas price
        res = self._make_eth_request("eth_gasPrice")
        if isinstance(res, str) and res.startswith("0x"):
            metrics["gas_price_gwei"] = round(int(res, 16) / 1e9, 2)
            
        # Latest block
        res = self._make_eth_request("eth_getBlockByNumber", ["latest", False])
        if isinstance(res, dict) and "error" not in res:
            if res.get("timestamp"): metrics["latest_block_time"] = int(res.get("timestamp", "0x0"), 16)
            if res.get("gasUsed"): metrics["gas_used"] = int(res.get("gasUsed", "0x0"), 16)
            if res.get("baseFeePerGas"): metrics["base_fee_gwei"] = int(res.get("baseFeePerGas", "0x0"), 16) / 1e9
            metrics["transactions_in_block"] = len(res.get("transactions", []))
            
        return metrics


# =============================================================================
# CoinGecko API
# =============================================================================

class CoinGeckoAPI:
    """Client for fetching cryptocurrency data from CoinGecko API"""
    
    BASE_URL = "https://api.coingecko.com/api/v3"
    COIN_IDS = {
        'BTC': 'bitcoin', 'ETH': 'ethereum', 'BNB': 'binancecoin',
        'SOL': 'solana', 'ADA': 'cardano', 'XRP': 'ripple',
        'DOGE': 'dogecoin', 'DOT': 'polkadot', 'MATIC': 'matic-network',
        'LTC': 'litecoin', 'ATOM': 'cosmos', 'ETC': 'ethereum-classic'
    }
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': 'Xore-Crypto-Predictor/1.0', 'Accept': 'application/json'})
        if api_key: self.session.headers.update({'x-cg-pro-api-key': api_key})

    def get_current_price(self, coin_ids: Union[str, List[str]], vs_currencies='usd', include_market_cap=False, include_24hr_vol=False, include_24hr_change=False, include_last_updated_at=False) -> Dict:
        """Get simple price data for coins"""
        if isinstance(coin_ids, list):
            # Map symbols to IDs
            processed_ids = [self.COIN_IDS.get(cid.upper(), cid.lower()) for cid in coin_ids]
            ids_str = ','.join(processed_ids)
        else:
            ids_str = self.COIN_IDS.get(coin_ids.upper(), coin_ids.lower())

        params = {
            'ids': ids_str,
            'vs_currencies': vs_currencies,
            'include_market_cap': str(include_market_cap).lower(),
            'include_24hr_vol': str(include_24hr_vol).lower(),
            'include_24hr_change': str(include_24hr_change).lower(),
            'include_last_updated_at': str(include_last_updated_at).lower()
        }
        
        try:
            r = self.session.get(f"{self.BASE_URL}/simple/price", params=params, timeout=10)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"Error fetching current price: {e}")
            return {}

    def get_market_data(self, vs_currency='usd', coin_ids=None, per_page=100) -> List[Dict]:
        params = {'vs_currency': vs_currency, 'per_page': min(per_page, 250)}
        if coin_ids:
            if isinstance(coin_ids, str): coin_ids = [coin_ids]
            processed = [self.COIN_IDS.get(cid.upper(), cid.lower()) for cid in coin_ids]
            params['ids'] = ','.join(processed)
        
        try:
            r = self.session.get(f"{self.BASE_URL}/coins/markets", params=params, timeout=10)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"Error fetching market data: {e}")
            return []

    def get_historical_market_chart_as_dataframe(self, coin_id, from_date, to_date, vs_currency='usd') -> pd.DataFrame:
        if coin_id.upper() in self.COIN_IDS: coin_id = self.COIN_IDS[coin_id.upper()]
        else: coin_id = coin_id.lower()
        
        # CoinGecko uses UNIX timestamp
        params = {
            'vs_currency': vs_currency,
            'from': str(int(from_date.timestamp())),
            'to': str(int(to_date.timestamp()))
        }
        
        try:
            r = self.session.get(f"{self.BASE_URL}/coins/{coin_id}/market_chart/range", params=params, timeout=30)
            r.raise_for_status()
            data = r.json()
            
            if not data or 'prices' not in data: return pd.DataFrame()
            
            df = pd.DataFrame(data['prices'], columns=['timestamp', 'price'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            if 'total_volumes' in data:
                v_df = pd.DataFrame(data['total_volumes'], columns=['timestamp', 'volume'])
                v_df['timestamp'] = pd.to_datetime(v_df['timestamp'], unit='ms')
                v_df.set_index('timestamp', inplace=True)
                df = df.join(v_df, how='outer')
                
            return df.sort_index()
            
        except Exception as e:
            print(f"Error fetching historical chart: {e}")
            return pd.DataFrame()


# =============================================================================
# Fear & Greed API
# =============================================================================

class FearGreedIndexAPI:
    BASE_URL = "https://api.alternative.me/fng/"
    
    def __init__(self, data_dir: Optional[str] = None):
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': 'Xore-Crypto-Predictor/1.0'})
        self.data_dir = Path(data_dir) if data_dir else Path(__file__).parent.parent.parent / "data" / "fear_greed_index"
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def get_latest(self) -> Optional[Dict]:
        try:
            r = self.session.get(self.BASE_URL, params={'limit': 1, 'format': 'json'}, timeout=10)
            r.raise_for_status()
            data = r.json()
            if 'data' in data and data['data']: return data['data'][0]
        except Exception as e:
            print(f"Error fetching FGI: {e}")
        return None

    def get_historical(self, limit: int = 0) -> pd.DataFrame:
        try:
            r = self.session.get(self.BASE_URL, params={'limit': limit, 'format': 'json'}, timeout=30)
            r.raise_for_status()
            data = r.json()
            if 'data' in data:
                df = pd.DataFrame(data['data'])
                # FGI timestamps are usually string integers of unixtime? checking doc...
                # Docs say "timestamp": "1517788800" (string)
                df['timestamp'] = pd.to_datetime(df['timestamp'].astype(int), unit='s', utc=True)
                df['value'] = df['value'].astype(int)
                df.set_index('timestamp', inplace=True)
                return df.sort_index()
        except Exception as e:
            print(f"Error fetching FGI historical: {e}")
    def merge_with_dataframe(self, df: pd.DataFrame, date_format: str = 'world') -> pd.DataFrame:
        """
        Merge Fear & Greed Index data with an existing dataframe.
        
        Args:
            df: DataFrame to merge with (must have datetime index)
            date_format: Date format of usage (unused here, kept for compatibility)
            
        Returns:
            DataFrame with 'fear_greed_value' and 'fear_greed_classification' columns
        """
        try:
            # Get historical data covering the dataframe range
            fgi_df = self.get_historical(limit=0)  # 0 means all
            
            if fgi_df.empty:
                print("⚠️  Warning: FGI data empty, filling with defaults")
                df['fear_greed_value'] = 50
                return df
                
            # Resample FGI to daily to match typical market data
            fgi_daily = fgi_df.resample('D').last()
            
            # Forward fill to handle weekends/holidays if any missing
            fgi_daily = fgi_daily.ffill()
            
            # Merge
            # Use left join to keep original dataframe rows
            merged = df.join(fgi_daily['value'], how='left')
            merged.rename(columns={'value': 'fear_greed_value'}, inplace=True)
            
            # Fill missing values (e.g., weekends or dates before FGI started)
            merged['fear_greed_value'] = merged['fear_greed_value'].fillna(method='ffill').fillna(50)
            
            # Add classification
            def classify(val):
                if val < 25: return 'Extreme Fear'
                elif val < 45: return 'Fear'
                elif val < 55: return 'Neutral'
                elif val < 75: return 'Greed'
                else: return 'Extreme Greed'
                
            merged['fear_greed_classification'] = merged['fear_greed_value'].apply(classify)
            
            return merged
            
        except Exception as e:
            print(f"Error merging FGI data: {e}")
            # Return original df with default values on error
            df['fear_greed_value'] = 50
            df['fear_greed_classification'] = 'Neutral'
            return df


# =============================================================================
# LiveCoinWatch Client
# =============================================================================

class LiveCoinWatchClient:
    BASE_URL = "https://api.livecoinwatch.com"
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("LIVECOINWATCH_API_KEY", "")
        if not self.api_key: raise ValueError("LiveCoinWatch API key required")
        self.headers = {'content-type': 'application/json', 'x-api-key': self.api_key}

    def _make_request(self, endpoint, data=None) -> Dict:
        try:
            r = requests.post(f"{self.BASE_URL}{endpoint}", json=data or {}, headers=self.headers, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"LCW Request Error: {e}")
            raise

    def get_coin_single(self, code: str, currency: str = "USD", meta: bool = False) -> Dict:
        """Get latest data for a single coin"""
        return self._make_request("/coins/single", {
            "currency": currency,
            "code": code,
            "meta": meta
        })

    def get_coin_history_dataframe(self, code: str, start_date: datetime, end_date: datetime, currency="USD") -> pd.DataFrame:
        start_ms = int(start_date.timestamp() * 1000)
        end_ms = int(end_date.timestamp() * 1000)
        
        try:
            data = self._make_request("/coins/single/history", {
                "currency": currency, "code": code, "start": start_ms, "end": end_ms, "meta": False
            })
            if 'history' not in data: return pd.DataFrame()
            
            df = pd.DataFrame(data['history'])
            df['timestamp'] = pd.to_datetime(df['date'], unit='ms')
            df.set_index('timestamp', inplace=True)
            df.rename(columns={'rate': 'close', 'cap': 'market_cap'}, inplace=True)
            df['open'] = df['close']
            df['high'] = df['close']
            df['low'] = df['close']
            return df[['open', 'high', 'low', 'close', 'volume', 'market_cap']]
        except Exception:
            return pd.DataFrame()


# =============================================================================
# Factory Functions
# =============================================================================

_ankr_client = None
def get_ankr_client() -> AnkrClient:
    global _ankr_client
    if not _ankr_client: _ankr_client = AnkrClient()
    return _ankr_client

_livecoinwatch_client = None
def get_livecoinwatch_client() -> LiveCoinWatchClient:
    global _livecoinwatch_client
    if not _livecoinwatch_client: 
        try: _livecoinwatch_client = LiveCoinWatchClient()
        except: return None
    return _livecoinwatch_client
