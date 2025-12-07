"""Parquet storage for market data"""
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict
import os
import pytz

class ParquetStorage:
    """Store and retrieve market data in Parquet format"""
    
    def __init__(self, base_path: Optional[str] = None):
        self.base_path = Path(base_path) if base_path else Path(__file__).parent.parent.parent / "data" / "raw"
        self.base_path.mkdir(parents=True, exist_ok=True)
    
    def save_market_data(
        self,
        symbol: str,
        data: pd.DataFrame,
        data_type: str = "market",
        frequency: str = "hourly"
    ) -> str:
        """Save market data to Parquet file"""
        # Create directory structure: data/raw/{data_type}/{symbol}/
        save_dir = self.base_path / data_type / symbol.lower()
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{symbol.lower()}_{frequency}_{timestamp}.parquet"
        filepath = save_dir / filename
        
        # Ensure index is preserved
        df = data.copy()
        if df.index.name is None:
            df.index.name = 'timestamp'
        
        # Reset index to include it in Parquet
        df_reset = df.reset_index()
        
        # Save to Parquet
        table = pa.Table.from_pandas(df_reset)
        pq.write_table(table, filepath, compression='snappy')
        
        return str(filepath)
    
    def load_market_data(
        self,
        symbol: str,
        data_type: str = "market",
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """Load market data from Parquet files (handles both flat and partitioned structures)"""
        # Try partitioned structure first (for on-chain data: asset=SYMBOL/year=YEAR/month=MONTH/)
        partitioned_dir = self.base_path / data_type / f"asset={symbol.upper()}_USDT"
        
        # Try simple structure (for market data: symbol/)
        simple_dir = self.base_path / data_type / symbol.lower()
        
        parquet_files = []
        
        # Check partitioned structure (Hive-style partitioning)
        if partitioned_dir.exists():
            # Find all parquet files recursively in partitioned structure
            parquet_files = sorted(partitioned_dir.rglob("*.parquet"))
            if parquet_files:
                print(f"📂 Found {len(parquet_files)} files in partitioned structure: {partitioned_dir}")
        
        # Fallback to simple structure
        if not parquet_files and simple_dir.exists():
            parquet_files = sorted(simple_dir.glob("*.parquet"))
            if parquet_files:
                print(f"📂 Found {len(parquet_files)} files in simple structure: {simple_dir}")
        
        if not parquet_files:
            return pd.DataFrame()
        
        # Read and concatenate all files
        dfs = []
        for file in parquet_files:
            try:
                # Read with schema promotion to handle type mismatches
                try:
                    table = pq.read_table(file)
                except Exception as schema_error:
                    # If schema error, try reading with schema promotion
                    try:
                        parquet_file = pq.ParquetFile(file)
                        # Get schema and promote types
                        schema = parquet_file.schema_arrow
                        table = parquet_file.read(use_pandas_metadata=True)
                    except:
                        # Last resort: read as pandas directly
                        df = pd.read_parquet(file, engine='pyarrow')
                        if 'asset' in df.columns:
                            df = df.drop(columns=['asset'])
                        if 'timestamp' in df.columns:
                            df['timestamp'] = pd.to_datetime(df['timestamp'])
                            df.set_index('timestamp', inplace=True)
                        dfs.append(df)
                        continue
                
                df = table.to_pandas()
                
                # Drop 'asset' column if present (redundant - we know from path)
                # This avoids schema incompatibility issues when concatenating
                if 'asset' in df.columns:
                    df = df.drop(columns=['asset'])
                
                # Set timestamp as index if present
                if 'timestamp' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                    df.set_index('timestamp', inplace=True)
                elif df.index.name == 'timestamp' or isinstance(df.index, pd.DatetimeIndex):
                    # Already has timestamp index
                    pass
                else:
                    # Try to infer timestamp from index
                    try:
                        df.index = pd.to_datetime(df.index)
                    except:
                        pass
                
                dfs.append(df)
            except Exception as e:
                # Try pandas read_parquet as fallback
                try:
                    df = pd.read_parquet(file, engine='pyarrow')
                    if 'asset' in df.columns:
                        df = df.drop(columns=['asset'])
                    if 'timestamp' in df.columns:
                        df['timestamp'] = pd.to_datetime(df['timestamp'])
                        df.set_index('timestamp', inplace=True)
                    dfs.append(df)
                except Exception as e2:
                    print(f"WARNING: Error reading {file.name}: {e2}")
                    continue
        
        if not dfs:
            return pd.DataFrame()
        
        # Concatenate and sort
        try:
            combined_df = pd.concat(dfs, ignore_index=False)
            combined_df.sort_index(inplace=True)
        except Exception as e:
            print(f"WARNING: Error concatenating dataframes: {e}")
            # Try with ignore_index=True as fallback
            combined_df = pd.concat(dfs, ignore_index=True)
            if 'timestamp' in combined_df.columns:
                combined_df['timestamp'] = pd.to_datetime(combined_df['timestamp'])
                combined_df.set_index('timestamp', inplace=True)
                combined_df.sort_index(inplace=True)
        
        if combined_df.empty:
            return combined_df
        
        # Normalize timezone of combined_df index if needed
        # Determine target timezone from the index
        target_tz = None
        if isinstance(combined_df.index, pd.DatetimeIndex):
            target_tz = combined_df.index.tz
        
        # Normalize start_date and end_date to match combined_df timezone
        # Convert to pandas Timestamp to ensure proper timezone handling
        if start_date:
            # Convert to pandas Timestamp first
            start_date_ts = pd.Timestamp(start_date)
            if target_tz is not None:
                # Index is timezone-aware, make start_date timezone-aware
                if start_date_ts.tz is None:
                    start_date_ts = start_date_ts.tz_localize('UTC')
                if start_date_ts.tz != target_tz:
                    start_date_ts = start_date_ts.tz_convert(target_tz)
            else:
                # Index is timezone-naive, make start_date timezone-naive
                if start_date_ts.tz is not None:
                    start_date_ts = start_date_ts.tz_localize(None)
            start_date = start_date_ts
        
        if end_date:
            # Convert to pandas Timestamp first
            end_date_ts = pd.Timestamp(end_date)
            if target_tz is not None:
                # Index is timezone-aware, make end_date timezone-aware
                if end_date_ts.tz is None:
                    end_date_ts = end_date_ts.tz_localize('UTC')
                if end_date_ts.tz != target_tz:
                    end_date_ts = end_date_ts.tz_convert(target_tz)
            else:
                # Index is timezone-naive, make end_date timezone-naive
                if end_date_ts.tz is not None:
                    end_date_ts = end_date_ts.tz_localize(None)
            end_date = end_date_ts
        
        # Filter by date range if provided
        if start_date:
            combined_df = combined_df[combined_df.index >= start_date]
        
        if end_date:
            combined_df = combined_df[combined_df.index <= end_date]
        
        return combined_df
    
    def get_latest_data(
        self,
        symbol: str,
        data_type: str = "market",
        hours: int = 24
    ) -> pd.DataFrame:
        """Get latest N hours of data"""
        end_date = datetime.now()
        start_date = datetime.fromtimestamp(end_date.timestamp() - (hours * 3600))
        
        return self.load_market_data(symbol, data_type, start_date, end_date)

