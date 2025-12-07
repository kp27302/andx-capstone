#!/usr/bin/env python3
"""
Aggregate second-level parquet data to daily aggregation.
Processes all parquet files in the partitioned structure and aggregates
second-level data into daily data points.
"""

import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
from datetime import datetime
import sys
import os

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

def aggregate_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate second-level data to daily data.
    
    Aggregation rules:
    - OHLC: open (first), high (max), low (min), close (last)
    - Volume: sum
    - Price/rate: last
    - Indicators: last value (they're already calculated)
    - Other metrics: mean or last depending on type
    """
    # Set timestamp as index if not already
    if 'timestamp' in df.columns:
        df = df.set_index('timestamp')
    
    # Ensure index is datetime
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    
    # Group by date (day)
    df_daily = df.groupby(df.index.date).agg({
        # OHLC - standard aggregation
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        
        # Volume - sum
        'volume': 'sum',
        
        # Price/rate - last
        'rate': 'last',
        
        # Market cap - last
        'cap': 'last',
        
        # Spread and midprice - mean
        'spread': 'mean',
        'midprice': 'mean',
        'imbalance': 'mean',
        
        # Moving averages - last (they're already calculated)
        'sma20': 'last',
        'sma50': 'last',
        'sma200': 'last',
        'ema12': 'last',
        'ema26': 'last',
        'ema50': 'last',
        'ema200': 'last',
        
        # Technical indicators - last (they're already calculated)
        'rsi14': 'last',
        'rsi9': 'last',
        'macd': 'last',
        'macd_signal': 'last',
        'macd_histogram': 'last',
        'bb_u': 'last',
        'bb_m': 'last',
        'bb_l': 'last',
        'bb_width': 'last',
        'bb_percent': 'last',
        'atr14': 'last',
        'atr20': 'last',
        'adx14': 'last',
        'williams_r': 'last',
        'stoch_k': 'last',
        'stoch_d': 'last',
        'cci20': 'last',
        'obv': 'last',
        'roc12': 'last',
        'mfi14': 'last',
        'realized_vol': 'last',
        'zret30': 'last',
        
        # Metadata - first (should be same for all rows in a day)
        'asset': 'first',
        'agent': 'first',
        'date': 'first',
    })
    
    # Convert date index back to datetime
    df_daily.index = pd.to_datetime(df_daily.index)
    
    # Reset index to have timestamp as column
    df_daily = df_daily.reset_index()
    df_daily.rename(columns={'index': 'timestamp'}, inplace=True)
    
    return df_daily

def process_parquet_file(file_path: Path, dry_run: bool = False) -> bool:
    """Process a single parquet file: read, aggregate, and save."""
    try:
        print(f"Processing: {file_path}")
        
        # Read parquet file
        df = pd.read_parquet(file_path)
        
        if df.empty:
            print(f"Empty file, skipping")
            return False
        
        original_rows = len(df)
        print(f"Original rows: {original_rows}")
        
        # Aggregate to daily
        df_daily = aggregate_to_daily(df)
        
        daily_rows = len(df_daily)
        print(f"Aggregated to {daily_rows} daily row(s)")
        
        if not dry_run:
            # Save back to same file
            df_daily.to_parquet(file_path, index=False, compression='snappy')
            print(f"Saved to {file_path}")
        
        return True
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return False

def process_directory(base_dir: Path, data_type: str, dry_run: bool = False):
    """Process all parquet files in a directory structure."""
    print(f"\n{'='*80}")
    print(f"Processing {data_type} data in: {base_dir}")
    print(f"{'='*80}")
    
    # Find all parquet files in partitioned structure
    parquet_files = sorted(base_dir.rglob("*.parquet"))
    
    if not parquet_files:
        print(f"No parquet files found in {base_dir}")
        return
    
    print(f"Found {len(parquet_files)} parquet file(s)")
    
    success_count = 0
    error_count = 0
    
    for file_path in parquet_files:
        if process_parquet_file(file_path, dry_run):
            success_count += 1
        else:
            error_count += 1
    
    print(f"\n{'='*80}")
    print(f"Summary for {data_type}:")
    print(f"Success: {success_count}")
    print(f"Errors: {error_count}")
    print(f"Total files: {len(parquet_files)}")
    print(f"{'='*80}")

def main():
    """Main function to process all market and onchain data."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Aggregate parquet files from seconds to daily')
    parser.add_argument('--dry-run', action='store_true', help='Show what would be done without saving')
    parser.add_argument('--market-only', action='store_true', help='Process only market data')
    parser.add_argument('--onchain-only', action='store_true', help='Process only onchain data')
    
    args = parser.parse_args()
    
    # Base data directory
    base_data_dir = Path(__file__).parent.parent / "data" / "raw"
    
    print("="*80)
    print("Parquet Daily Aggregation Script")
    print("="*80)
    print(f"Base directory: {base_data_dir}")
    print(f"Dry run: {args.dry_run}")
    print("="*80)
    
    # Process market data
    if not args.onchain_only:
        market_dir = base_data_dir / "market"
        if market_dir.exists():
            process_directory(market_dir, "market", args.dry_run)
        else:
            print(f"Market directory not found: {market_dir}")
    
    # Process onchain data
    if not args.market_only:
        onchain_dir = base_data_dir / "onchain"
        if onchain_dir.exists():
            process_directory(onchain_dir, "onchain", args.dry_run)
        else:
            print(f"Onchain directory not found: {onchain_dir}")
    
    print("\n" + "="*80)
    print("Aggregation complete!")
    print("="*80)

if __name__ == "__main__":
    main()

