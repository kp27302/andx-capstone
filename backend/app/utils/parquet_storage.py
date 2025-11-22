"""Parquet storage for market data"""
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict
import os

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
        """Load market data from Parquet files"""
        load_dir = self.base_path / data_type / symbol.lower()
        
        if not load_dir.exists():
            return pd.DataFrame()
        
        # Load all Parquet files in directory
        parquet_files = sorted(load_dir.glob("*.parquet"))
        
        if not parquet_files:
            return pd.DataFrame()
        
        # Read and concatenate all files
        dfs = []
        for file in parquet_files:
            table = pq.read_table(file)
            df = table.to_pandas()
            
            # Set timestamp as index if present
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df.set_index('timestamp', inplace=True)
            
            dfs.append(df)
        
        if not dfs:
            return pd.DataFrame()
        
        # Concatenate and sort
        combined_df = pd.concat(dfs, ignore_index=False)
        combined_df.sort_index(inplace=True)
        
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

