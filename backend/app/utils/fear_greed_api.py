"""Fear and Greed Index API integration
API: https://api.alternative.me/fng/
"""
import requests
import pandas as pd
from datetime import datetime
from typing import Optional, Dict, List
import time
import json
from pathlib import Path


class FearGreedIndexAPI:
    """Client for fetching Fear and Greed Index data"""
    
    BASE_URL = "https://api.alternative.me/fng/"
    
    def __init__(self, data_dir: Optional[str] = None):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Xore-Crypto-Predictor/1.0'
        })
        # Set data directory for local files
        if data_dir:
            self.data_dir = Path(data_dir)
        else:
            # Default to backend/data/fear_greed_index
            self.data_dir = Path(__file__).parent.parent.parent / "data" / "fear_greed_index"
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def _load_from_local_file(self) -> Optional[pd.DataFrame]:
        """Load historical data from local JSON file"""
        # Look for JSON files in the data directory
        json_files = sorted(self.data_dir.glob("fgi_historical_*.json"))
        
        if not json_files:
            return None
        
        # Use the most recent file
        local_file = json_files[-1]
        
        try:
            with open(local_file, 'r') as f:
                data = json.load(f)
            
            # Convert the dictionary format to DataFrame
            # Format: {"2025-01-01": {"value": 66, "value_classification": "Greed", ...}, ...}
            records = []
            for date_str, values in data.items():
                record = {
                    'timestamp': pd.to_datetime(date_str),
                    'value': int(values.get('value', 0)),
                    'value_classification': values.get('value_classification', '')
                }
                if 'time_until_update' in values:
                    record['time_until_update'] = values['time_until_update']
                records.append(record)
            
            df = pd.DataFrame(records)
            if 'timestamp' in df.columns:
                df = df.set_index('timestamp')
                df = df.sort_index()
            
            print(f"Loaded Fear and Greed Index from local file: {local_file.name}")
            return df
            
        except Exception as e:
            print(f"Error loading local Fear and Greed Index file: {e}")
            return None
    
    def get_latest(self, format: str = 'json', date_format: str = '') -> Optional[Dict]:
        """
        Get the latest Fear and Greed Index value
        
        Args:
            format: 'json' or 'csv' (default: 'json')
            date_format: 'us', 'cn', 'kr', 'world', or '' for unixtime (default: '')
        
        Returns:
            Dictionary with latest FNG data or None if error
        """
        params = {
            'limit': 1,
            'format': format,
            'date_format': date_format
        }
        
        try:
            response = self.session.get(self.BASE_URL, params=params, timeout=10)
            response.raise_for_status()
            
            if format == 'csv':
                # Parse CSV response
                lines = response.text.strip().split('\n')
                if len(lines) < 2:
                    return None
                
                headers = lines[0].split(',')
                values = lines[1].split(',')
                data = dict(zip(headers, values))
                
                return {
                    'value': int(data.get('value', 0)),
                    'value_classification': data.get('value_classification', ''),
                    'timestamp': data.get('timestamp', ''),
                    'time_until_update': data.get('time_until_update', None)
                }
            else:
                # JSON response
                data = response.json()
                if 'data' in data and len(data['data']) > 0:
                    return data['data'][0]
                return None
                
        except requests.exceptions.RequestException as e:
            print(f"Error fetching Fear and Greed Index: {e}")
            return None
    
    def get_historical(
        self, 
        limit: int = 0, 
        format: str = 'json', 
        date_format: str = '',
        use_local: bool = True
    ) -> pd.DataFrame:
        """
        Get historical Fear and Greed Index data
        Uses local file if available, otherwise falls back to API
        
        Args:
            limit: Number of results (0 for all available, default: 0)
            format: 'json' or 'csv' (default: 'json')
            date_format: 'us', 'cn', 'kr', 'world', or '' for unixtime (default: '')
            use_local: Whether to use local file first (default: True)
        
        Returns:
            DataFrame with historical FNG data
        """
        # Try to load from local file first
        if use_local:
            local_df = self._load_from_local_file()
            if local_df is not None and not local_df.empty:
                # Apply limit if specified
                if limit > 0:
                    local_df = local_df.tail(limit)
                return local_df
        
        # Fall back to API if local file not available
        params = {
            'limit': limit,
            'format': format,
            'date_format': date_format if date_format else 'world'  # Default to world for CSV
        }
        
        try:
            response = self.session.get(self.BASE_URL, params=params, timeout=30)
            response.raise_for_status()
            
            if format == 'csv':
                # Parse CSV
                from io import StringIO
                df = pd.read_csv(StringIO(response.text))
                if 'timestamp' in df.columns:
                    if date_format == '':
                        # Convert unixtime to datetime
                        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
                    else:
                        df['timestamp'] = pd.to_datetime(df['timestamp'])
                    df = df.set_index('timestamp')
                return df
            else:
                # JSON response
                data = response.json()
                if 'data' in data:
                    df = pd.DataFrame(data['data'])
                    
                    # Convert timestamp
                    if 'timestamp' in df.columns:
                        if date_format == '':
                            # Unixtime - try to convert as integer first
                            try:
                                # Check if it's actually a string that looks like a date
                                if isinstance(df['timestamp'].iloc[0], str) and '-' in str(df['timestamp'].iloc[0]):
                                    # It's a date string, parse normally (world format: DD-MM-YYYY)
                                    df['timestamp'] = pd.to_datetime(df['timestamp'], dayfirst=True)
                                else:
                                    # It's unixtime
                                    df['timestamp'] = pd.to_datetime(df['timestamp'].astype(int), unit='s')
                            except (ValueError, TypeError):
                                # Fallback to normal datetime parsing
                                df['timestamp'] = pd.to_datetime(df['timestamp'], dayfirst=True)
                        else:
                            # Date format specified - parse as date string
                            # World format is DD-MM-YYYY, US is MM/DD/YYYY, CN/KR is YYYY-MM-DD
                            if date_format == 'world':
                                df['timestamp'] = pd.to_datetime(df['timestamp'], dayfirst=True)
                            else:
                                df['timestamp'] = pd.to_datetime(df['timestamp'])
                        df = df.set_index('timestamp')
                    
                    # Convert value to int
                    if 'value' in df.columns:
                        df['value'] = df['value'].astype(int)
                    
                    # Sort by timestamp (oldest first)
                    df = df.sort_index()
                    
                    return df
                
                return pd.DataFrame()
                
        except requests.exceptions.RequestException as e:
            print(f"Error fetching historical Fear and Greed Index: {e}")
            return pd.DataFrame()
    
    def get_for_date_range(
        self, 
        start_date: datetime, 
        end_date: datetime,
        date_format: str = 'world',
        use_local: bool = True
    ) -> pd.DataFrame:
        """
        Get Fear and Greed Index data for a specific date range
        Uses local file if available, otherwise falls back to API
        
        Args:
            start_date: Start datetime
            end_date: End datetime
            date_format: Date format ('us', 'cn', 'kr', 'world')
            use_local: Whether to use local file first (default: True)
        
        Returns:
            DataFrame filtered by date range
        """
        # Get all historical data (from local file if available)
        df = self.get_historical(limit=0, format='json', date_format=date_format, use_local=use_local)
        
        if df.empty:
            return df
        
        # Filter by date range - ensure both are timezone-aware
        if df.index.tz is None:
            df.index = df.index.tz_localize('UTC')
        if start_date.tz is None:
            start_date = start_date.tz_localize('UTC')
        if end_date.tz is None:
            end_date = end_date.tz_localize('UTC')
        
        # Normalize timezones
        if df.index.tz != start_date.tz:
            df.index = df.index.tz_convert(start_date.tz)
        
        mask = (df.index >= start_date) & (df.index <= end_date)
        filtered_df = df[mask].copy()
        
        return filtered_df
    
    def merge_with_dataframe(
        self, 
        df: pd.DataFrame, 
        date_format: str = 'world',
        use_local: bool = True
    ) -> pd.DataFrame:
        """
        Merge Fear and Greed Index data with existing DataFrame
        Uses local file if available, otherwise falls back to API
        
        Args:
            df: DataFrame with datetime index
            date_format: Date format for API
            use_local: Whether to use local file first (default: True)
        
        Returns:
            DataFrame with FNG columns added
        """
        if df.empty or not isinstance(df.index, pd.DatetimeIndex):
            return df
        
        # Get date range from dataframe
        start_date = pd.Timestamp(df.index.min())
        end_date = pd.Timestamp(df.index.max())
        
        # Ensure timezone-aware if needed
        if start_date.tz is None:
            start_date = start_date.tz_localize('UTC')
        if end_date.tz is None:
            end_date = end_date.tz_localize('UTC')
        
        # Fetch FNG data (from local file if available)
        fng_df = self.get_for_date_range(start_date, end_date, date_format, use_local=use_local)
        
        if fng_df.empty:
            print("WARNING: No Fear and Greed Index data available")
            return df
        
        # Resample FNG to match dataframe frequency (if needed)
        # FNG is typically daily, so we'll forward fill if dataframe is higher frequency
        # Optimize for large datasets by using merge_asof which is much faster
        if len(df) > len(fng_df):
            # Higher frequency dataframe - use merge_asof for better performance on large datasets
            # This is much faster than reindex + ffill for millions of rows
            try:
                # Reset index temporarily for merge_asof (requires sorted data)
                df_reset = df.reset_index()
                fng_reset = fng_df.reset_index()
                
                # Ensure both are sorted by timestamp
                df_reset = df_reset.sort_values('timestamp')
                fng_reset = fng_reset.sort_values('timestamp')
                
                # Merge using asof (forward fill) - this is O(n log n) vs O(n*m) for reindex
                merged = pd.merge_asof(
                    df_reset[['timestamp']],
                    fng_reset[['timestamp', 'value', 'value_classification']],
                    on='timestamp',
                    direction='forward'
                )
                
                # Set index back and extract FNG columns
                merged = merged.set_index('timestamp')
                fng_resampled = merged[['value', 'value_classification']]
                
            except Exception as e:
                # Fallback to reindex if merge_asof fails
                print(f"Using fallback merge method: {e}")
                fng_resampled = fng_df.reindex(df.index, method='ffill')
        else:
            # Same or lower frequency - merge directly
            fng_resampled = fng_df.reindex(df.index)
        
        # Merge
        result_df = df.copy()
        
        # Add FNG columns
        if 'value' in fng_resampled.columns:
            result_df['fear_greed_value'] = fng_resampled['value']
        if 'value_classification' in fng_resampled.columns:
            # Convert classification to numeric (optional)
            classification_map = {
                'Extreme Fear': 0,
                'Fear': 25,
                'Neutral': 50,
                'Greed': 75,
                'Extreme Greed': 100
            }
            result_df['fear_greed_classification'] = fng_resampled['value_classification']
            result_df['fear_greed_numeric'] = result_df['fear_greed_classification'].map(classification_map)
            # Fill NaN with value if available
            if 'fear_greed_value' in result_df.columns:
                result_df['fear_greed_numeric'] = result_df['fear_greed_numeric'].fillna(
                    result_df['fear_greed_value']
                )
        
        return result_df
