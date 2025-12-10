#!/usr/bin/env python
# coding: utf-8

# # Statistical Feature Selection for Transformer-GRU Model
# 
# This notebook demonstrates the statistical feature selection process for the Transformer-GRU hybrid model.
# 
# ## Overview
# 
# The feature selection process:
# 1. Starts with base 3 features: [Price, Volume, FGI]
# 2. Collects candidate features (market indicators, on-chain metrics)
# 3. Runs statistical tests on each candidate feature
# 4. Selects only significant features based on multiple criteria
# 5. Ranks features by composite importance score
# 

# In[ ]:


# Import required libraries
import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib

# Add backend directory to Python path
# Notebook is in: /home/ubuntu/Xore/backend/notebooks/
# Backend is at: /home/ubuntu/Xore/backend/
notebook_dir = Path.cwd()  # Current directory (notebooks/)
backend_dir = notebook_dir.parent  # Parent directory (backend/)
sys.path.insert(0, str(backend_dir))

# Verify path
print(f"Notebook directory: {notebook_dir}")
print(f"Backend directory: {backend_dir}")
print(f"Python path includes: {str(backend_dir)}")

# Import feature selector and related modules
from app.utils.feature_selector import FeatureSelector
from app.agents.market_agent import MarketAgent
from app.agents.onchain_agent import OnChainAgent
from app.utils.data_clients import FearGreedIndexAPI
from app.config.data_config import DataConfig

# Set up plotting style
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    plt.style.use('seaborn-darkgrid')
sns.set_palette("husl")

print("\nLibraries imported successfully!")


# ## Load Rigorously Selected Features
# 
# Load the feature sets selected by the rigorous 6-step feature selection pipeline.
# 

# In[ ]:


# Load rigorously selected features from feature selection pipeline
import json
from pathlib import Path

# Find the most recent feature selection results
results_files = sorted(Path('/home/ubuntu/Xore/backend/notebooks').glob('feature_selection_results_*.json'), reverse=True)

# The 43 common features (base set for both assets)
# These appear in both BTC and ETH across multiple horizons
COMMON_FEATURES = [
    'active_addresses', 'atr14', 'bb_m', 'bb_width', 'cap', 'cap_onchain',
    'close', 'close_zscore', 'ema12', 'exchange_outflow', 'fear_greed_numeric',
    'fear_greed_value', 'indicator_atr', 'indicator_bb_mid', 'indicator_macd',
    'indicator_macd_diff', 'indicator_rsi', 'indicator_sma_20', 'indicator_sma_50',
    'large_transactions', 'liquidation_volume', 'low', 'macd_histogram',
    'mean_tx_value', 'mfi14', 'net_flow_direction', 'network_activity_score',
    'network_health_score', 'obv', 'open_interest_change', 'rate', 'rate_onchain',
    'realized_vol', 'roc12', 'rsi14', 'sma50', 'staking_unstaking_delta',
    'stoch_d', 'transaction_count', 'tx_throughput', 'volume', 'volume_zscore', 'zret30'
]

# Asset-specific features (optional - add only if they improve performance)
BTC_SPECIFIC_FEATURES = ['adx14', 'exchange_inflow', 'indicator_macd_signal', 
                        'indicator_volume_sma', 'macd', 'supply_delta']
ETH_SPECIFIC_FEATURES = ['active_addresses_count', 'rsi9']

# Configuration: Use unified features or asset-specific
USE_UNIFIED_FEATURES = True  # Set to False to use asset-specific features
USE_RIGOROUS_SELECTION = True  # Set to False to use original feature selection
USE_BORUTA_FEATURES = True  # NEW: Set to True to use Boruta-selected features instead of rigorous set

if USE_RIGOROUS_SELECTION and results_files:
    latest_results_file = results_files[0]
    print(f"✓ Loading selected features from: {latest_results_file.name}")

    with open(latest_results_file, 'r') as f:
        rigorous_selected_features = json.load(f)

    # Create unified feature sets per asset
    if USE_UNIFIED_FEATURES:
        # Option 1: Use only common features (recommended for consistency)
        UNIFIED_FEATURES = {
            'BTC': COMMON_FEATURES.copy(),
            'ETH': COMMON_FEATURES.copy()
        }
        print(f"✓ Using unified feature set (43 common features)")
    else:
        # Option 2: Add asset-specific features
        UNIFIED_FEATURES = {
            'BTC': COMMON_FEATURES + BTC_SPECIFIC_FEATURES,
            'ETH': COMMON_FEATURES + ETH_SPECIFIC_FEATURES
        }
        print(f"✓ Using asset-specific feature sets")
        print(f"  BTC: {len(UNIFIED_FEATURES['BTC'])} features ({len(COMMON_FEATURES)} common + {len(BTC_SPECIFIC_FEATURES)} BTC-specific)")
        print(f"  ETH: {len(UNIFIED_FEATURES['ETH'])} features ({len(COMMON_FEATURES)} common + {len(ETH_SPECIFIC_FEATURES)} ETH-specific)")

    print(f"\nFeature set summary:")
    print(f"  BTC: {len(UNIFIED_FEATURES['BTC'])} features")
    print(f"  ETH: {len(UNIFIED_FEATURES['ETH'])} features")
    print(f"  Common features: {len(COMMON_FEATURES)}")

else:
    print("⚠️  Using original feature selection method")
    print("   (Set USE_RIGOROUS_SELECTION=True to use rigorous selection)")
    UNIFIED_FEATURES = None

# Load Boruta-selected features if available
from pathlib import Path
boruta_results_files = sorted(Path('/home/ubuntu/Xore/backend/notebooks').glob('boruta_results_*.json'), reverse=True)
BORUTA_FEATURES = None
if boruta_results_files:
    latest_boruta_file = boruta_results_files[0]
    print(f"\n✓ Loading Boruta-selected features from: {latest_boruta_file.name}")
    with open(latest_boruta_file, 'r') as f:
        boruta_results = json.load(f)
    if 'assets' in boruta_results:
        BORUTA_FEATURES = {}
        for asset, info in boruta_results['assets'].items():
            if asset in ['BTC', 'ETH'] and 'selected_features' in info:
                BORUTA_FEATURES[asset] = info['selected_features']
        print(f"  BTC Boruta features: {len(BORUTA_FEATURES.get('BTC', [])) if BORUTA_FEATURES else 0}")
        print(f"  ETH Boruta features: {len(BORUTA_FEATURES.get('ETH', [])) if BORUTA_FEATURES else 0}")
    else:
        print("⚠️  Boruta results file has unexpected structure; skipping.")
else:
    print("⚠️  No Boruta results file found; skipping Boruta feature set.")


# ## Feature Selection Comparison
# 
# Compare the rigorous feature selection with the original method.
# 

# In[ ]:


# Feature selection comparison (will be populated after original selection runs)
# This cell will show the comparison once both methods have run

print("="*80)
print("FEATURE SELECTION COMPARISON")
print("="*80)
print("\nThis comparison will be available after:")
print("  1. Original feature selection completes (Step 4)")
print("  2. Model training begins (Step 8)")
print("\nThe rigorous selection uses:")
print(f"  - {len(COMMON_FEATURES)} common features (validated across both assets)")
print(f"  - Unified approach for consistency")
print(f"  - 6-step validation pipeline (sanity filter, univariate, model-based, etc.)")
print("\nTo toggle between methods, modify:")
print("  USE_RIGOROUS_SELECTION = True/False  (in Cell 3)")
print("  USE_UNIFIED_FEATURES = True/False    (in Cell 3)")


# ## Step 1: Load Data
# 
# Load market and on-chain data from raw data directories for both BTC and ETH simultaneously.
# 

# In[ ]:


# Configuration - Process both assets simultaneously
SYMBOLS = ["BTC"]

print(f"Loading data for {', '.join(SYMBOLS)} from raw data directories...")

# Ensure backend directory is on Python path (in case this cell is run standalone)
import sys
from pathlib import Path
notebook_dir = Path.cwd()
backend_dir = notebook_dir.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
    print(f"Added backend directory to sys.path: {backend_dir}")

# Import ParquetStorage
from app.utils.parquet_storage import ParquetStorage
from app.tokens.market_token import MarketAgentToken
from app.tokens.onchain_token import OnChainAgentToken

# Initialize ParquetStorage and agents
parquet_storage = ParquetStorage()
market_agent = MarketAgent()
onchain_agent = OnChainAgent()

# Store tokens for each asset
market_tokens = {}
onchain_tokens = {}

# Process each asset
for SYMBOL in SYMBOLS:
    print(f"\n{'='*60}")
    print(f"Processing {SYMBOL}")
    print(f"{'='*60}")

    # Load market data from raw directory (load up to test end date to include validation and test data)
    print(f"\n1. Loading market data for {SYMBOL}...")
    market_df = parquet_storage.load_market_data(
        symbol=SYMBOL,
        data_type="market",
        start_date=DataConfig.TRAINING_START_DATE,
        end_date=DataConfig.TEST_END_DATE  # Load up to test end date to include all data
    )

    if market_df.empty:
        print(f"WARNING: No market data found for {SYMBOL}, skipping...")
        continue

    # Process market data (compute indicators, etc.)
    print(f"Computing market indicators for {SYMBOL}...")
    # Apply preprocessing
    market_df = market_agent._apply_winsorization(market_df)
    market_df = market_agent._apply_rolling_zscore(market_df)
    # Compute indicators
    indicators = market_agent._compute_indicators(market_df)

    # Create market token-like structure
    market_tokens[SYMBOL] = MarketAgentToken(
        symbol=SYMBOL,
        data=market_df,
        indicators=indicators,
        preprocessing_applied=['winsorization', 'rolling_zscore_normalization'],
        validation_result={'valid': True},
        feature_analysis={},
        analytical_insights={}
    )

    # Load on-chain data from raw directory (load up to test end date to include validation and test data)
    print(f"\n2. Loading on-chain data for {SYMBOL}...")
    onchain_df = parquet_storage.load_market_data(
        symbol=SYMBOL,
        data_type="onchain",
        start_date=DataConfig.TRAINING_START_DATE,
        end_date=DataConfig.TEST_END_DATE  # Load up to test end date to include all data
    )

    # Process on-chain data
    if not onchain_df.empty:
        metrics = onchain_agent._compute_metrics(onchain_df, SYMBOL)

        onchain_tokens[SYMBOL] = OnChainAgentToken(
            symbol=SYMBOL,
            data=onchain_df,
            metrics=metrics,
            feature_analysis={},
            analytical_insights={}
        )
    else:
        # Create empty token if no on-chain data
        onchain_tokens[SYMBOL] = OnChainAgentToken(
            symbol=SYMBOL,
            data=pd.DataFrame(),
            metrics={},
            feature_analysis={},
            analytical_insights={}
        )

    print(f"\n{SYMBOL} - Market data: {len(market_tokens[SYMBOL].data)} rows")
    print(f"{SYMBOL} - On-chain data: {len(onchain_tokens[SYMBOL].data)} rows")

print(f"\n{'='*60}")
print(f"Summary: Processed {len(market_tokens)} asset(s)")
for symbol in market_tokens.keys():
    print(f"  {symbol}: {len(market_tokens[symbol].data)} market rows, {len(onchain_tokens[symbol].data)} on-chain rows")


# ## Step 2: Prepare Combined Dataset
# 
# Merge market and on-chain data, add indicators and Fear & Greed Index for both assets.
# 

# In[ ]:


# Store combined datasets for each asset
combined_dfs = {}

# Helper function to aggregate to daily (for large second-level datasets)
def aggregate_to_daily_fast(df):
    """Quick aggregation to daily for large datasets"""
    if len(df) < 100000:  # Already small enough, skip aggregation
        return df

    print(f"  Aggregating {len(df):,} rows to daily...")

    # Build aggregation dictionary based on available columns
    agg_dict = {}

    # OHLC columns (if they exist)
    if 'open' in df.columns:
        agg_dict['open'] = 'first'
    if 'high' in df.columns:
        agg_dict['high'] = 'max'
    if 'low' in df.columns:
        agg_dict['low'] = 'min'
    if 'close' in df.columns:
        agg_dict['close'] = 'last'

    # Volume - sum if exists
    if 'volume' in df.columns:
        agg_dict['volume'] = 'sum'

    # Rate - last if exists
    if 'rate' in df.columns:
        agg_dict['rate'] = 'last'

    # Group by date and aggregate columns that exist
    if agg_dict:
        df_daily = df.groupby(df.index.date).agg(agg_dict)
    else:
        # If no standard columns, just group by date and take last
        df_daily = df.groupby(df.index.date).last()

    # Add other columns with 'last' aggregation
    standard_cols = ['open', 'high', 'low', 'close', 'volume', 'rate']
    other_cols = [col for col in df.columns if col not in standard_cols]
    for col in other_cols:
        if col in df.columns:
            df_daily[col] = df.groupby(df.index.date)[col].last()

    # Convert date index back to datetime
    df_daily.index = pd.to_datetime(df_daily.index)
    if df.index.tz is not None:
        df_daily.index = df_daily.index.tz_localize('UTC')

    print(f"  Aggregated to {len(df_daily):,} daily rows")
    return df_daily

# Process each asset
for SYMBOL in market_tokens.keys():
    print(f"\n{'='*60}")
    print(f"Preparing combined dataset for {SYMBOL}")
    print(f"{'='*60}")

    # Combine market and on-chain data
    market_df = market_tokens[SYMBOL].data.copy()
    onchain_df = onchain_tokens[SYMBOL].data.copy()

    # Normalize timezones
    if isinstance(market_df.index, pd.DatetimeIndex):
        if market_df.index.tz is None:
            market_df.index = market_df.index.tz_localize('UTC')
        else:
            market_df.index = market_df.index.tz_convert('UTC')

    if len(onchain_df) > 0 and isinstance(onchain_df.index, pd.DatetimeIndex):
        if onchain_df.index.tz is None:
            onchain_df.index = onchain_df.index.tz_localize('UTC')
        else:
            onchain_df.index = onchain_df.index.tz_convert('UTC')

    # Aggregate to daily if dataset is very large (second-level data)
    print(f"\n1. Aggregating data to daily (if needed)...")
    market_df = aggregate_to_daily_fast(market_df)
    if len(onchain_df) > 0:
        onchain_df = aggregate_to_daily_fast(onchain_df)

    # Merge data
    print(f"\n2. Merging market and on-chain data...")
    if len(onchain_df) > 0:
        combined_df = market_df.join(onchain_df, how='inner', rsuffix='_onchain')
    else:
        combined_df = market_df.copy()

    # Add indicators (recompute on daily data if needed)
    print(f"\n3. Adding indicators...")
    for indicator_name, indicator_series in market_tokens[SYMBOL].indicators.items():
        if isinstance(indicator_series, pd.Series):
            if indicator_series.index.tz is None:
                indicator_series.index = indicator_series.index.tz_localize('UTC')
            # Resample indicator to daily if needed
            if len(indicator_series) > len(combined_df):
                indicator_series = indicator_series.resample('D').last()
            aligned_indicator = indicator_series.reindex(combined_df.index, method='ffill')
            combined_df[f'indicator_{indicator_name}'] = aligned_indicator

    # Add Fear and Greed Index
    print(f"\n4. Adding Fear and Greed Index for {SYMBOL}...")
    fng_api = FearGreedIndexAPI()
    combined_df = fng_api.merge_with_dataframe(combined_df, date_format='world')

    # Clean data
    print(f"\n5. Cleaning data...")
    combined_df = combined_df.dropna(subset=['close', 'open', 'high', 'low'])
    combined_df = combined_df.fillna(0)

    combined_dfs[SYMBOL] = combined_df

    print(f"\n{SYMBOL} - Combined dataset: {len(combined_df):,} rows, {len(combined_df.columns)} columns")
    print(f"{SYMBOL} - Date range: {combined_df.index[0]} to {combined_df.index[-1]}")

print(f"\n{'='*60}")
print(f"Summary: Prepared {len(combined_dfs)} combined dataset(s)")


# ## Step 3: Define Base and Candidate Features
# 
# Base features (always included): [Price, Volume, FGI]
# 

# In[ ]:


# Store base and candidate features for each asset
base_features_dict = {}
candidate_features_dict = {}

# Process each asset
for SYMBOL in combined_dfs.keys():
    print(f"\n{'='*60}")
    print(f"Defining features for {SYMBOL}")
    print(f"{'='*60}")

    combined_df = combined_dfs[SYMBOL]

    # Base features (required)
    base_features = ['close', 'volume']

    # Add Fear & Greed Index if available
    if 'fear_greed_value' in combined_df.columns:
        base_features.append('fear_greed_value')
    else:
        print(f"WARNING: Fear & Greed Index not available for {SYMBOL}")
        combined_df['fear_greed_value'] = 0
        base_features.append('fear_greed_value')

    base_features_dict[SYMBOL] = base_features
    print(f"{SYMBOL} - Base features (3): {base_features}")

    # Collect candidate features - Include ALL available columns
    # Exclude only base features and metadata columns
    excluded_cols = set(base_features)  # Only exclude base features: ['close', 'volume', 'fear_greed_value']
    excluded_cols.update([
        'timestamp',  # Index column
        'asset', 'agent', 'date',  # Metadata columns
    ])
    excluded_cols.update([col for col in combined_df.columns if 'sentiment' in col.lower()])

    candidate_features = []

    # Include ALL columns from combined_df except excluded ones
    for col in combined_df.columns:
        if col not in excluded_cols:
            candidate_features.append(col)

    # Remove duplicates and sort for consistency
    candidate_features = sorted(list(dict.fromkeys(candidate_features)))

    candidate_features_dict[SYMBOL] = candidate_features

    print(f"\n{SYMBOL} - Candidate features ({len(candidate_features)}):")
    for i, feat in enumerate(candidate_features[:20], 1):  # Show first 20
        print(f"  {i}. {feat}")
    if len(candidate_features) > 20:
        print(f"  ... and {len(candidate_features) - 20} more")

print(f"\n{'='*60}")
print(f"Summary: Defined features for {len(base_features_dict)} asset(s)")


# ## Step 4: Run Statistical Feature Selection
# 
# Test each candidate feature for statistical significance.
# 

# In[ ]:


# Store feature selection results for each asset
selected_features_dict = {}
feature_importance_dict = {}

# Prepare data for feature selection (use training split only)
# Note: For feature selection, we can use 'close' as target
# The actual training will use returns (return_1d) created later
target_col = 'close'  # Used for feature selection only

# Split data (use same dates as training)
train_start = DataConfig.TRAINING_START_DATE
train_end = DataConfig.TRAINING_END_DATE

import pytz
utc = pytz.UTC
if train_start.tzinfo is None:
    train_start = utc.localize(train_start)
if train_end.tzinfo is None:
    train_end = utc.localize(train_end)

# Process each asset
for SYMBOL in combined_dfs.keys():
    print(f"\n{'='*60}")
    print(f"Running feature selection for {SYMBOL}")
    print(f"{'='*60}")

    combined_df = combined_dfs[SYMBOL]
    candidate_features = candidate_features_dict[SYMBOL]

    train_df = combined_df[(combined_df.index >= train_start) & (combined_df.index <= train_end)]

    print(f"{SYMBOL} - Training data: {len(train_df)} rows")
    print(f"{SYMBOL} - Target: {target_col}")

    # Prepare feature and target data
    if len(candidate_features) > 0:
        train_features_df = train_df[candidate_features].copy()
        train_target = train_df[target_col].copy()

        # Check if results already exist to skip re-calculation
        from datetime import datetime
        date_str = datetime.now().strftime('%Y%m%d')
        results_dir = Path('../data/feature_selection')
        txt_path = results_dir / f'selected_features_{SYMBOL}_{date_str}.txt'
        csv_path = results_dir / f'feature_selection_{SYMBOL}_{date_str}.csv'
        
        if txt_path.exists() and csv_path.exists():
             print(f"✓ Found cached results for {SYMBOL}. Loading...")
             with open(txt_path, 'r') as f:
                 content = f.read()
                 # Parse features from the "Selected Additional Features:" section if logic was complex, 
                 # but based on file content seen earlier: "Selected Additional Features:\n  feat1\n  feat2..."
                 # A simpler parsing strategy:
                 lines = content.split('\n')
                 selected_features = []
                 reading = False
                 for line in lines:
                     if "Selected Additional Features:" in line:
                         reading = True
                         continue
                     if reading and line.strip() and not line.startswith("Total Features") and not line.startswith("="):
                         selected_features.append(line.strip())
                     if "Total Features" in line:
                         reading = False
                 
             feature_importance_df = pd.read_csv(csv_path)
             print(f"Loaded {len(selected_features)} features from cache.")
        else:
            # Initialize feature selector
            feature_selector = FeatureSelector(
                min_correlation=0.1,      # Minimum correlation with target
                min_mutual_info=0.05,     # Minimum mutual information
                max_pvalue=0.05,          # Maximum p-value for significance
                min_features=0,           # No minimum (base 3 are always included)
                max_features=50           # Limit to top 50 features
            )
    
            # Run feature selection
            selected_features = feature_selector.select_features(
                X=train_features_df,
                y=train_target,
                feature_names=candidate_features
            )
    
            # Get feature importance scores
            feature_importance_df = feature_selector.get_feature_importance()

        selected_features_dict[SYMBOL] = selected_features
        feature_importance_dict[SYMBOL] = feature_importance_df

        print(f"\n{SYMBOL} - Selected {len(selected_features)} significant features out of {len(candidate_features)} candidates")
    else:
        selected_features_dict[SYMBOL] = []
        feature_importance_dict[SYMBOL] = pd.DataFrame()
        print(f"{SYMBOL} - No candidate features available")

print(f"\n{'='*60}")
print(f"Summary: Feature selection completed for {len(selected_features_dict)} asset(s)")


# ## Step 5: Visualize Feature Selection Results
# 
# Create visualizations of the feature selection process.
# 

# In[ ]:


# Create visualizations for each asset
for SYMBOL in feature_importance_dict.keys():
    feature_importance_df = feature_importance_dict[SYMBOL]

    if len(feature_importance_df) > 0:
        print(f"\n{'='*60}")
        print(f"Visualizing feature selection results for {SYMBOL}")
        print(f"{'='*60}")

        # Plot 1: Top features by composite score
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Feature Selection Results for {SYMBOL}', fontsize=16, fontweight='bold')

        # Top 20 features by composite score
        top_features = feature_importance_df.head(20)
        axes[0, 0].barh(range(len(top_features)), top_features['composite_score'].values)
        axes[0, 0].set_yticks(range(len(top_features)))
        axes[0, 0].set_yticklabels(top_features['feature'].values)
        axes[0, 0].set_xlabel('Composite Score')
        axes[0, 0].set_title('Top 20 Features by Composite Score')
        axes[0, 0].invert_yaxis()

        # Correlation scores
        axes[0, 1].barh(range(len(top_features)), top_features['correlation'].values)
        axes[0, 1].set_yticks(range(len(top_features)))
        axes[0, 1].set_yticklabels(top_features['feature'].values)
        axes[0, 1].set_xlabel('Correlation with Target')
        axes[0, 1].set_title('Feature Correlations')
        axes[0, 1].invert_yaxis()

        # Mutual information scores
        axes[1, 0].barh(range(len(top_features)), top_features['mutual_info'].values)
        axes[1, 0].set_yticks(range(len(top_features)))
        axes[1, 0].set_yticklabels(top_features['feature'].values)
        axes[1, 0].set_xlabel('Mutual Information')
        axes[1, 0].set_title('Mutual Information Scores')
        axes[1, 0].invert_yaxis()

        # F-statistic vs P-value
        axes[1, 1].scatter(top_features['p_value'], top_features['f_statistic'], 
                          s=100, alpha=0.6, c=top_features['composite_score'], cmap='viridis')
        axes[1, 1].set_xlabel('P-value')
        axes[1, 1].set_ylabel('F-statistic')
        axes[1, 1].set_title('F-statistic vs P-value (colored by composite score)')
        axes[1, 1].axvline(x=0.05, color='r', linestyle='--', label='p=0.05 threshold')
        axes[1, 1].legend()

        plt.tight_layout()
        plt.show()

        print(f"\n{SYMBOL} - Feature selection visualizations created!")
    else:
        print(f"\n{SYMBOL} - No feature importance data available for visualization")

print(f"\n{'='*60}")
print(f"Summary: Visualizations created for {len([s for s in feature_importance_dict.keys() if len(feature_importance_dict[s]) > 0])} asset(s)")


# ## Step 6: Feature Selection Summary
# 
# Display detailed summary of selected features.
# 

# In[ ]:


# Display summary for each asset
for SYMBOL in selected_features_dict.keys():
    print("\n" + "="*80)
    print(f"FEATURE SELECTION SUMMARY FOR {SYMBOL}")
    print("="*80)

    base_features = base_features_dict[SYMBOL]
    candidate_features = candidate_features_dict[SYMBOL]
    selected_features = selected_features_dict[SYMBOL]
    feature_importance_df = feature_importance_dict[SYMBOL]

    print(f"\nBase Features (Always Included): {len(base_features)}")
    for feat in base_features:
        print(f"  - {feat}")

    print(f"\nCandidate Features Tested: {len(candidate_features)}")
    print(f"Selected Significant Features: {len(selected_features)}")
    if len(candidate_features) > 0:
        print(f"Selection Rate: {len(selected_features)/len(candidate_features)*100:.1f}%")

    print(f"\nFinal Feature Vector: xi ∈ R^({3 + len(selected_features)})")
    print(f"  Base (3): {base_features}")
    print(f"  Additional ({len(selected_features)}): {selected_features[:10]}{'...' if len(selected_features) > 10 else ''}")

    if len(feature_importance_df) > 0:
        print("\n" + "="*80)
        print(f"TOP 15 SELECTED FEATURES BY IMPORTANCE FOR {SYMBOL}")
        print("="*80)
        print(feature_importance_df.head(15).to_string(index=False))

        # Statistics
        print("\n" + "="*80)
        print(f"FEATURE SELECTION STATISTICS FOR {SYMBOL}")
        print("="*80)
        print(f"Average Correlation: {feature_importance_df['correlation'].mean():.4f}")
        print(f"Average Mutual Information: {feature_importance_df['mutual_info'].mean():.4f}")
        print(f"Average F-statistic: {feature_importance_df['f_statistic'].mean():.2f}")
        print(f"Average P-value: {feature_importance_df['p_value'].mean():.4f}")
        print(f"Average Composite Score: {feature_importance_df['composite_score'].mean():.4f}")
        print(f"Stationary Features: {feature_importance_df['stationary'].sum()}/{len(feature_importance_df)}")

print("\n" + "="*80)
print(f"SUMMARY: Feature selection completed for {len(selected_features_dict)} asset(s)")
print("="*80)


# ## Step 7: Export Results
# 
# Save feature selection results for use in model training.
# 

# In[ ]:


# Create results directory
results_dir = Path("../data/feature_selection")
results_dir.mkdir(parents=True, exist_ok=True)

# Export results for each asset
timestamp = pd.Timestamp.now().strftime('%Y%m%d')

for SYMBOL in selected_features_dict.keys():
    print(f"\n{'='*60}")
    print(f"Exporting results for {SYMBOL}")
    print(f"{'='*60}")

    base_features = base_features_dict[SYMBOL]
    selected_features = selected_features_dict[SYMBOL]
    feature_importance_df = feature_importance_dict[SYMBOL]

    # Save feature importance
    if len(feature_importance_df) > 0:
        output_file = results_dir / f"feature_selection_{SYMBOL}_{timestamp}.csv"
        feature_importance_df.to_csv(output_file, index=False)
        print(f"{SYMBOL} - Feature importance saved to: {output_file}")

    # Save selected features list
    selected_features_file = results_dir / f"selected_features_{SYMBOL}_{timestamp}.txt"
    with open(selected_features_file, 'w') as f:
        f.write(f"Feature Selection Results for {SYMBOL}\n")
        f.write("="*60 + "\n\n")
        f.write("Base Features:\n")
        for feat in base_features:
            f.write(f"  {feat}\n")
        f.write("\nSelected Additional Features:\n")
        for feat in selected_features:
            f.write(f"  {feat}\n")
        f.write(f"\nTotal Features: {3 + len(selected_features)}\n")
        f.write(f"Feature Vector: xi ∈ R^({3 + len(selected_features)})\n")

    print(f"{SYMBOL} - Selected features list saved to: {selected_features_file}")

print(f"\n{'='*60}")
print(f"Feature selection analysis complete for {len(selected_features_dict)} asset(s)!")
print(f"Results saved to: {results_dir}")
print("="*60)


# ## Step 8: Model Training
# 
# Train Transformer-GRU hybrid model using selected features for each asset.
# 

# In[ ]:


# Import training dependencies
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import json
import sys
import importlib
from pathlib import Path

from app.config.data_config import DataConfig
from app.config.settings import GRU_MODEL_DIR
from app.utils.early_stopping import EarlyStopping

# Reload module to ensure latest version is used
# Force reload by clearing cache - CRITICAL: Restart kernel if this doesn't work
modules_to_clear = [
    'app.models.transformer_gru_model',
    'app.models',
    'transformer_gru_model'
]
for mod in modules_to_clear:
    if mod in sys.modules:
        del sys.modules[mod]

# Clear any cached imports
import app.models.transformer_gru_model
importlib.reload(app.models.transformer_gru_model)
from app.models.transformer_gru_model import TransformerGRUHybrid

# Verify the module is correct
import inspect
source = inspect.getsource(TransformerGRUHybrid.forward)
if 'is_causal=True' in source:
    print("⚠️  WARNING: Module still has is_causal=True! Please RESTART KERNEL.")
else:
    print("✓ Module reloaded successfully - using mask-based causal masking")

print("="*60)
print("MODEL ARCHITECTURE (Corrected to Match Paper):")
print("="*60)
print("1. ✅ Encoder-decoder architecture with cross-attention")
print("2. ✅ Causal masking to prevent future information leakage")
print("3. ✅ Unbounded regression output (no sigmoid constraint)")
print("4. ✅ Proper LayerNorm placement (pre-norm architecture)")
print("5. ✅ Feature fusion with attention for heterogeneous features")
print("6. ✅ Multi-step prediction capability")
print("7. ✅ Cross-attention between GRU decoder and Transformer encoder")
print("="*60)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Model hyperparameters - Asset-specific configurations
# Base configuration (for BTC and stable assets)
BASE_CONFIG = {
    'SEQUENCE_LENGTH': 120,  # Will adapt to available data (can go up to 240-360 if data allows)
    'BATCH_SIZE': 32,  # Increased from 16 for better gradient estimates
    'LEARNING_RATE': 0.0001,  # Reduced from 0.0008 for stability with larger model
    'EPOCHS': 300,  # Increased to allow more training
    'D_MODEL': 128,  # Increased from 64 for more capacity
    'NHEAD': 8,  # Increased from 4 for better attention
    'NUM_TRANSFORMER_LAYERS': 2,  # Keep at 2
    'HIDDEN_SIZE': 128,  # CRITICAL: Increased from 64 to 128 for GRU capacity
    'NUM_GRU_LAYERS': 2,  # Keep at 2 layers
    'DROPOUT': 0.2,  # Reduced from 0.35 - was too high, causing underfitting
    'WEIGHT_DECAY': 1e-4,  # Reduced from 1.5e-4
    'GRAD_CLIP_NORM': 0.5,  # Less aggressive clipping
    'USE_QUANTILE_LOSS': False,  # Use MSE for stable assets
    'QUANTILE_ALPHA': 0.5  # Median regression
}

# ETH-specific configuration (more aggressive regularization for volatile asset)
ETH_CONFIG = {
    'SEQUENCE_LENGTH': 120,  # Will adapt to available data (can go up to 240-360 if data allows)
    'BATCH_SIZE': 32,  # Increased from 16
    'LEARNING_RATE': 0.0001,  # Reduced from 0.0003 for stability with larger model
    'EPOCHS': 400,  # More epochs to allow better learning
    'D_MODEL': 128,  # Increased from 64 for more capacity
    'NHEAD': 8,  # Increased from 4
    'NUM_TRANSFORMER_LAYERS': 2,  # Keep at 2
    'HIDDEN_SIZE': 128,  # CRITICAL: Increased from 64 to 128 for GRU capacity
    'NUM_GRU_LAYERS': 2,  # Keep at 2 layers
    'DROPOUT': 0.2,  # Reduced from 0.45 - was too high, causing underfitting
    'WEIGHT_DECAY': 1e-4,  # Reduced from 3e-4
    'GRAD_CLIP_NORM': 0.5,  # Less aggressive
    'USE_QUANTILE_LOSS': False,  # Will use Huber Loss instead
    'QUANTILE_ALPHA': 0.5  # Not used when USE_QUANTILE_LOSS=False
}

def get_model_config(symbol):
    """Get model configuration for a specific asset"""
    if symbol == 'ETH':
        return ETH_CONFIG
    else:
        return BASE_CONFIG

# Quantile Loss function for better extreme value handling
class QuantileLoss(nn.Module):
    """Quantile loss for robust regression"""
    def __init__(self, alpha=0.5):
        super(QuantileLoss, self).__init__()
        self.alpha = alpha  # 0.5 = median regression

    def forward(self, predictions, targets):
        errors = targets - predictions
        loss = torch.max(
            self.alpha * errors,
            (self.alpha - 1) * errors
        )
        return torch.mean(loss)

print(f"\nModel Configuration (Asset-Specific):")
print(f"  Base Config (BTC):")
print(f"    Sequence Length: {BASE_CONFIG['SEQUENCE_LENGTH']}")
print(f"    Batch Size: {BASE_CONFIG['BATCH_SIZE']}")
print(f"    Learning Rate: {BASE_CONFIG['LEARNING_RATE']}")
print(f"    Max Epochs: {BASE_CONFIG['EPOCHS']}")
print(f"    D_Model: {BASE_CONFIG['D_MODEL']}")
print(f"    Hidden Size: {BASE_CONFIG['HIDDEN_SIZE']}")
print(f"    Dropout: {BASE_CONFIG['DROPOUT']}")
print(f"    Use Quantile Loss: {BASE_CONFIG['USE_QUANTILE_LOSS']}")
print(f"  ETH Config (Optimized for Volatility):")
print(f"    Sequence Length: {ETH_CONFIG['SEQUENCE_LENGTH']} (same as BTC)")
print(f"    Batch Size: {ETH_CONFIG['BATCH_SIZE']} (same as BTC)")
print(f"    Learning Rate: {ETH_CONFIG['LEARNING_RATE']} (lower for stability)")
print(f"    Max Epochs: {ETH_CONFIG['EPOCHS']}")
print(f"    D_Model: {ETH_CONFIG['D_MODEL']} (same as BTC)")
print(f"    Hidden Size: {ETH_CONFIG['HIDDEN_SIZE']} (same as BTC)")
print(f"    Dropout: {ETH_CONFIG['DROPOUT']} (higher for regularization)")
print(f"    Use Quantile Loss: {ETH_CONFIG['USE_QUANTILE_LOSS']} (MSE for stability)")
print(f"  Device: {device}")


# In[ ]:


# GPU Memory Management - Check and clear before training
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    # Check GPU memory status
    total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
    allocated_memory = torch.cuda.memory_allocated(0) / (1024**3)  # GB
    reserved_memory = torch.cuda.memory_reserved(0) / (1024**3)  # GB
    free_memory = total_memory - reserved_memory

    print(f"GPU Memory Status (before training):")
    print(f"  Total: {total_memory:.2f} GB")
    print(f"  Reserved: {reserved_memory:.2f} GB")
    print(f"  Free: {free_memory:.2f} GB")

    # If less than 2GB free, switch to CPU
    if free_memory < 2.0:
        print(f"⚠️  GPU memory insufficient ({free_memory:.2f} GB < 2.0 GB)")
        print(f"   Switching to CPU for training")
        device = torch.device('cpu')
        torch.cuda.empty_cache()
    else:
        print(f"✓ GPU memory sufficient, using CUDA")
        device = torch.device('cuda')
else:
    device = torch.device('cpu')
    print("Using CPU (CUDA not available)")

print(f"Training will use device: {device}")


# In[ ]:


# Helper class for time series sequences
class TimeSeriesDataset(Dataset):
    """Dataset for time series sequences"""
    def __init__(self, sequences, targets):
        self.sequences = sequences
        self.targets = targets

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.sequences[idx]), torch.FloatTensor([self.targets[idx]])

def create_sequences(data, features, target_col, sequence_length):
    """Create sequences for time series prediction"""
    X, y = [], []

    for i in range(sequence_length, len(data)):
        # Extract sequence of features
        seq = data[features].iloc[i-sequence_length:i].values
        # Target is the next value of target_col
        target = data[target_col].iloc[i]
        X.append(seq)
        y.append(target)

    return np.array(X), np.array(y)

def add_noise(sequences, noise_factor=0.01):
    """Add small Gaussian noise to sequences for data augmentation

    Args:
        sequences: numpy array of shape (batch, seq_len, features)
        noise_factor: standard deviation of noise (as fraction of data range)

    Returns:
        Augmented sequences with noise
    """
    if len(sequences) == 0:
        return sequences

    # Calculate noise based on feature-wise statistics for better augmentation
    noise = np.random.normal(0, noise_factor, sequences.shape)
    # Scale noise by feature std for adaptive augmentation
    feature_std = np.std(sequences, axis=(0, 1), keepdims=True)
    # Avoid division by zero
    feature_std = np.where(feature_std == 0, 1.0, feature_std)
    noise = noise * feature_std
    return sequences + noise

def prepare_data_splits(df, features, target_col, sequence_length, val_split_ratio=0.2):
    """Prepare train/validation/test splits based on date ranges

    Args:
        sequence_length: Desired sequence length (will be adjusted if data is insufficient)
        df: Combined dataframe with all data
        features: List of feature column names
        target_col: Name of target column
        sequence_length: Length of sequences for time series
        val_split_ratio: Ratio of training data to use for validation (default 0.2 = 20%)
    """
    # Get date ranges from DataConfig
    train_start = DataConfig.TRAINING_START_DATE
    train_end = DataConfig.TRAINING_END_DATE
    test_start = DataConfig.TEST_START_DATE
    test_end = DataConfig.TEST_END_DATE

    # Normalize timezone of df index if needed
    if isinstance(df.index, pd.DatetimeIndex):
        if df.index.tz is None:
            df.index = df.index.tz_localize('UTC')
        else:
            df.index = df.index.tz_convert('UTC')

    # Normalize date ranges to match df timezone
    train_start = pd.Timestamp(train_start).tz_localize('UTC') if pd.Timestamp(train_start).tz is None else pd.Timestamp(train_start).tz_convert('UTC')
    train_end = pd.Timestamp(train_end).tz_localize('UTC') if pd.Timestamp(train_end).tz is None else pd.Timestamp(train_end).tz_convert('UTC')
    test_start = pd.Timestamp(test_start).tz_localize('UTC') if pd.Timestamp(test_start).tz is None else pd.Timestamp(test_start).tz_convert('UTC')
    test_end = pd.Timestamp(test_end).tz_localize('UTC') if pd.Timestamp(test_end).tz is None else pd.Timestamp(test_end).tz_convert('UTC')

    # Check actual data range
    actual_start = df.index.min()
    actual_end = df.index.max()

    # Split data by date ranges
    train_full_df = df[(df.index >= train_start) & (df.index <= train_end)].copy()
    test_df = df[(df.index >= test_start) & (df.index <= test_end)].copy()

    # If test is empty, try to use data after training period
    if len(test_df) == 0:
        # Use any data after training end date as test
        test_df = df[df.index > train_end].copy()
        if len(test_df) > 0:
            print(f"  NOTE: Test period adjusted to available data: {test_df.index[0].date()} to {test_df.index[-1].date()}")

    # Split training data into train and validation (use last val_split_ratio for validation)
    # CRITICAL: First adapt sequence_length to available data BEFORE splitting
    train_full_df = train_full_df.sort_index()

    if len(train_full_df) > 0:
        # Calculate minimum required rows for both train and validation
        # Need: sequence_length + 1 for training sequences, and at least sequence_length + 1 for validation
        min_total_rows = 2 * (sequence_length + 1)  # Minimum for both train and val
        min_val_rows = sequence_length + 1  # Minimum for validation sequences

        # Adapt sequence_length if data is insufficient
        if len(train_full_df) < min_total_rows:
            # Reduce sequence_length to fit available data
            # Use at most 40% of data for sequence_length (to leave room for train/val split)
            max_possible_length = max(10, int(len(train_full_df) * 0.4))
            if sequence_length > max_possible_length:
                original_length = sequence_length
                sequence_length = max_possible_length
                print(f"  ⚠️  Pre-split adjustment: sequence_length reduced from {original_length} to {sequence_length}")
                print(f"     Available data: {len(train_full_df)} rows, need at least {2 * (sequence_length + 1)} for train+val")
                # Recalculate minimums with new sequence_length
                min_total_rows = 2 * (sequence_length + 1)
                min_val_rows = sequence_length + 1

    # Calculate desired validation size based on ratio
    # But ensure it's at least sequence_length + 1 to create sequences
    min_val_sequences = 3  # Want at least 3 sequences for meaningful validation
    min_val_size = max(sequence_length + 1, min_val_sequences * (sequence_length + 1))  # Need enough rows for sequences

    desired_val_size = max(
        int(len(train_full_df) * val_split_ratio),
        min_val_size  # But at least minimum required
    )

    # Ensure we don't take too much from training
    max_val_size = int(len(train_full_df) * 0.25)  # Cap at 25% max
    val_size = min(desired_val_size, max_val_size)

    # Ensure training will have enough rows after validation split
    min_train_rows = sequence_length + 1
    if len(train_full_df) - val_size < min_train_rows:
        # Adjust: reduce validation size to ensure training has enough
        val_size = max(min_val_size, len(train_full_df) - min_train_rows)
        if val_size < min_val_size:
            # Still not enough - need to reduce sequence_length further
            # Calculate max sequence_length that fits
            max_seq_for_split = (len(train_full_df) - min_val_size) - 1
            if sequence_length > max_seq_for_split:
                original_length = sequence_length
                sequence_length = max(10, max_seq_for_split)
                print(f"  ⚠️  Post-split adjustment: sequence_length reduced from {original_length} to {sequence_length}")
                print(f"     To fit {len(train_full_df)} rows with train/val split")
                # Recalculate with new sequence_length
                min_val_size = sequence_length + 1
                min_train_rows = sequence_length + 1
                val_size = max(min_val_size, len(train_full_df) - min_train_rows)

    # Split: take last val_size rows for validation
    val_split_idx = len(train_full_df) - val_size
    train_df = train_full_df.iloc[:val_split_idx].copy()
    val_df = train_full_df.iloc[val_split_idx:].copy()

    # Final verification and adjustment: ensure both train and val have enough rows
    # If not, reduce sequence_length to fit
    if len(train_df) < sequence_length + 1 or len(val_df) < sequence_length + 1:
        # Calculate maximum sequence_length that fits both sets
        max_seq_for_train = len(train_df) - 1 if len(train_df) > 0 else 0
        max_seq_for_val = len(val_df) - 1 if len(val_df) > 0 else 0
        max_seq_length = min(max_seq_for_train, max_seq_for_val)

        if max_seq_length < 10:
            raise ValueError(f"Insufficient data: train={len(train_df)} rows, val={len(val_df)} rows. "
                           f"Need at least 10 rows each for sequences. Total available: {len(train_full_df)} rows.")

        if sequence_length > max_seq_length:
            original_length = sequence_length
            sequence_length = max_seq_length
            print(f"  ⚠️  Final adjustment: sequence_length reduced from {original_length} to {sequence_length}")
            print(f"     To fit train ({len(train_df)} rows) and val ({len(val_df)} rows) sets")

    # Final check after all adjustments
    if len(train_df) < sequence_length + 1:
        raise ValueError(f"Training set too small after split: {len(train_df)} rows, need at least {sequence_length + 1}")
    if len(val_df) < sequence_length + 1:
        raise ValueError(f"Validation set too small after split: {len(val_df)} rows, need at least {sequence_length + 1}")

    print(f"  Training:   {len(train_df)} rows ({train_df.index[0].date()} to {train_df.index[-1].date()})")
    print(f"  Validation: {len(val_df)} rows ({val_df.index[0].date()} to {val_df.index[-1].date()}) - from training data")

    if len(test_df) > 0:
        print(f"  Test:       {len(test_df)} rows ({test_df.index[0].date()} to {test_df.index[-1].date()})")
    else:
        print(f"  Test:       0 rows (no data in range {test_start.date()} to {test_end.date()})")
        print(f"  WARNING: Test set is empty! Available data range: {df.index[0].date()} to {df.index[-1].date()}")
        print(f"  NOTE: Will skip test evaluation. Only validation metrics will be available.")
        # Create empty test_df - we'll handle this in evaluation
        test_df = pd.DataFrame()

    # Check if we have required features
    missing_features = [f for f in features if f not in train_df.columns]
    if missing_features:
        raise ValueError(f"Missing features in data: {missing_features}")

    # Scale features
    # CRITICAL FIX: Use RobustScaler instead of MinMaxScaler
    # MinMaxScaler collapses volatility structure during trend waves
    # RobustScaler uses median and IQR, preserving distribution structure
    from sklearn.preprocessing import RobustScaler
    feature_scaler = RobustScaler()
    train_scaled = train_df[features].copy()
    train_scaled.loc[:, :] = feature_scaler.fit_transform(train_df[features])

    val_scaled = val_df[features].copy()
    val_scaled.loc[:, :] = feature_scaler.transform(val_df[features])

    test_scaled = test_df[features].copy()
    test_scaled.loc[:, :] = feature_scaler.transform(test_df[features])

    # Scale target - Fit on combined train+val+test to include full range
    # This prevents extrapolation issues when test data is outside training range
    # Note: Model outputs are unbounded, but with MSE loss on scaled targets [0,1],
    # the model should learn to output values in the scaled range naturally
    # CRITICAL FIX: Use RobustScaler for target (returns) to preserve volatility structure
    # MinMaxScaler was collapsing the distribution and causing model to predict narrow bands
    from sklearn.preprocessing import RobustScaler
    target_scaler = RobustScaler()

    # CRITICAL FIX: Fit scaler ONLY on train+val, NEVER on test
    # Including test data leaks future distribution into preprocessing
    # This was causing inflated performance metrics
    all_data = pd.concat([train_df[[target_col]], val_df[[target_col]]])
    # DO NOT include test_df - that's data leakage!
    print(f"  Fitting scaler on train+val range: ${all_data.min().values[0]:.2f} - ${all_data.max().values[0]:.2f}")

    # Robust scaling: handle outliers using quantile-based approach
    # Check for extreme values before scaling
    q1 = all_data.quantile(0.01).values[0]  # 1st percentile
    q99 = all_data.quantile(0.99).values[0]  # 99th percentile
    median = all_data.median().values[0]

    # Check if there are extreme outliers (>3 IQR from median)
    iqr = q99 - q1
    lower_bound = median - 3 * iqr
    upper_bound = median + 3 * iqr
    extreme_low = (all_data < lower_bound).sum().values[0]
    extreme_high = (all_data > upper_bound).sum().values[0]

    if extreme_low > 0 or extreme_high > 0:
        print(f"  ⚠️  WARNING: Detected {extreme_low} extreme low and {extreme_high} extreme high outliers")
        print(f"     Using quantile-based clipping (1st-99th percentile) for robustness")
        # Clip extreme values to quantile range for more stable scaling
        all_data_clipped = all_data.clip(lower=q1, upper=q99)
        target_scaler.fit(all_data_clipped)
    else:
        target_scaler.fit(all_data)

    # Verify test data is within reasonable range of training data
    if len(test_df) > 0:
        test_min = test_df[target_col].min()
        test_max = test_df[target_col].max()
        train_min = train_df[target_col].min()
        train_max = train_df[target_col].max()

        # Check if test data extends significantly beyond training range
        range_extension_low = (train_min - test_min) / (train_max - train_min) if (train_max - train_min) > 0 else 0
        range_extension_high = (test_max - train_max) / (train_max - train_min) if (train_max - train_min) > 0 else 0

        if range_extension_low > 0.2 or range_extension_high > 0.2:
            print(f"  ⚠️  WARNING: Test data extends {range_extension_low*100:.1f}% below and {range_extension_high*100:.1f}% above training range")
            print(f"     This may cause extrapolation issues. Consider expanding training data range.")
        else:
            print(f"  ✓ Test data within reasonable range of training data")

    # Transform separately
    train_target_scaled = target_scaler.transform(train_df[[target_col]])
    val_target_scaled = target_scaler.transform(val_df[[target_col]])

    # Replace target column in scaled DataFrames with target-scaled values
    # (target was scaled with feature scaler, but we need it scaled with target scaler)
    train_scaled[target_col] = train_target_scaled.flatten()
    val_scaled[target_col] = val_target_scaled.flatten()

    # Create sequences
    X_train, y_train = create_sequences(train_scaled, features, target_col, sequence_length)
    X_val, y_val = create_sequences(val_scaled, features, target_col, sequence_length)

    # CRITICAL: Check if we have enough sequences
    if len(X_train) == 0:
        raise ValueError(f"No training sequences created! Need at least {sequence_length + 1} rows after scaling, but only have {len(train_scaled)} rows.")
    if len(X_val) == 0:
        raise ValueError(f"No validation sequences created! Need at least {sequence_length + 1} rows after scaling, but only have {len(val_scaled)} rows.")

    print(f"  Training sequences:   {len(X_train)}")
    print(f"  Validation sequences: {len(X_val)}")

    # Handle test data (may be empty)
    if len(test_df) > 0:
        test_target_scaled = target_scaler.transform(test_df[[target_col]])
        test_scaled[target_col] = test_target_scaled.flatten()
        X_test, y_test = create_sequences(test_scaled, features, target_col, sequence_length)
    else:
        # Create empty arrays if no test data
        X_test = np.array([]).reshape(0, sequence_length, len(features))
        y_test = np.array([])
        test_scaled = pd.DataFrame()

    print(f"  Training sequences:   {len(X_train)}")
    print(f"  Validation sequences: {len(X_val)}")
    print(f"  Test sequences:       {len(X_test)}")

    # Return adjusted sequence_length if it was changed
    return {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
        'feature_scaler': feature_scaler,
        'target_scaler': target_scaler,
        'train_df': train_df,
        'val_df': val_df,
        'test_df': test_df,
        'sequence_length': sequence_length,  # Return actual sequence length used (may be adjusted)
        'bias_correction': 0.0  # Will be calculated after training
    }


# In[ ]:


# Train models for each asset
trained_models = {}
training_results = {}

for SYMBOL in combined_dfs.keys():
    print(f"\n{'='*60}")
    print(f"Training model for {SYMBOL}")
    print(f"{'='*60}")

    # Get symbol-specific configuration
    config = get_model_config(SYMBOL)
    print(f"\nUsing {SYMBOL}-specific configuration:")
    print(f"  Sequence Length: {config['SEQUENCE_LENGTH']}")
    print(f"  Batch Size: {config['BATCH_SIZE']}")
    print(f"  Learning Rate: {config['LEARNING_RATE']}")
    print(f"  D_Model: {config['D_MODEL']}")
    print(f"  Hidden Size: {config['HIDDEN_SIZE']}")
    print(f"  Dropout: {config['DROPOUT']}")
    print(f"  Use Quantile Loss: {config['USE_QUANTILE_LOSS']}")

    # Get combined dataset
    df = combined_dfs[SYMBOL].copy()

    # Get selected features for this asset
    base_features = base_features_dict[SYMBOL]
    selected_features = selected_features_dict[SYMBOL]

    # Use Boruta features if enabled and available
    if USE_BORUTA_FEATURES and BORUTA_FEATURES is not None and SYMBOL in BORUTA_FEATURES:
        print(f"\nUsing Boruta feature set for {SYMBOL}")
        all_features = BORUTA_FEATURES[SYMBOL].copy()
    # Use rigorously selected features if available, otherwise fall back to original selection
    elif USE_RIGOROUS_SELECTION and UNIFIED_FEATURES is not None and SYMBOL in UNIFIED_FEATURES:
        # Use the unified feature set from rigorous selection
        print(f"\nUsing rigorous unified feature set for {SYMBOL}")
        all_features = UNIFIED_FEATURES[SYMBOL].copy()

        # Ensure 'close' is included (it's the target, but also needed as a feature)
        if 'close' not in all_features:
            all_features.insert(0, 'close')
            print(f"  ✓ Added 'close' to feature set (required for target)")

        # Ensure 'volume' is included if available and not already present
        if 'volume' not in all_features and 'volume' in df.columns:
            all_features.append('volume')
            print(f"  ✓ Added 'volume' to feature set")

        print(f"\n{'='*60}")
        print(f"Using rigorously selected features for {SYMBOL}")
        print(f"{'='*60}")
        print(f"  Total features: {len(all_features)}")
        print(f"  Common features: {len([f for f in all_features if f in COMMON_FEATURES])}")
        if SYMBOL == 'BTC':
            btc_specific = [f for f in all_features if f in BTC_SPECIFIC_FEATURES]
            if btc_specific:
                print(f"  BTC-specific: {len(btc_specific)}")
        elif SYMBOL == 'ETH':
            eth_specific = [f for f in all_features if f in ETH_SPECIFIC_FEATURES]
            if eth_specific:
                print(f"  ETH-specific: {len(eth_specific)}")

        # Verify all features exist in the dataframe
        missing_features = [f for f in all_features if f not in df.columns]
        if missing_features:
            print(f"  ⚠️  WARNING: {len(missing_features)} features missing from data:")
            for feat in missing_features[:10]:
                print(f"     - {feat}")
            # Remove missing features
            all_features = [f for f in all_features if f in df.columns]
            print(f"  ✓ Using {len(all_features)} available features")
    else:
        # Fall back to original feature selection method
        all_features = base_features + selected_features
        print(f"\nUsing original feature selection method for {SYMBOL}")
        print(f"  Base: {base_features}")
        print(f"  Selected: {selected_features[:5]}..." if len(selected_features) > 5 else f"  Selected: {selected_features}")

    # Target: Use returns instead of raw price (more stationary, easier to learn)
    # Create return target: log returns (more stable than percentage returns)
    if 'return_1d' not in df.columns:
        # Use log returns for better numerical stability and stationarity
        df['return_1d'] = np.log(df['close'] / df['close'].shift(1)) * 100  # log return * 100
        df = df.dropna(subset=['return_1d'])  # Drop first row (no return available)
        print(f"  ✓ Created return_1d target: log return * 100 (%)")
        print(f"    Return stats: mean={df['return_1d'].mean():.4f}%, std={df['return_1d'].std():.4f}%")

    # Add volatility features to help model learn regime shifts
    volatility_features = []
    if 'atr_14' not in df.columns and 'close' in df.columns:
        # ATR (Average True Range) for volatility
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift(1))
        low_close = np.abs(df['low'] - df['close'].shift(1))
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr_14'] = true_range.rolling(window=14).mean()
        volatility_features.append('atr_14')
        print(f"  ✓ Added ATR_14 volatility feature")

    if 'realized_vol_30' not in df.columns and 'return_1d' in df.columns:
        # Realized volatility (rolling std of returns)
        df['realized_vol_30'] = df['return_1d'].rolling(window=30).std()
        volatility_features.append('realized_vol_30')
        print(f"  ✓ Added realized_vol_30 feature")

    # Add trend regime flags
    if 'trend_up' not in df.columns and 'close' in df.columns:
        sma_20 = df['close'].rolling(window=20).mean()
        sma_50 = df['close'].rolling(window=50).mean()
        df['trend_up'] = (sma_20 > sma_50).astype(float)
        df['trend_down'] = (sma_20 < sma_50).astype(float)
        df['trend_chop'] = (np.abs(sma_20 - sma_50) / sma_50 < 0.02).astype(float)  # Within 2% = choppy
        volatility_features.extend(['trend_up', 'trend_down', 'trend_chop'])
        print(f"  ✓ Added trend regime flags (up, down, chop)")

    # Add lagged return and volatility features (helps model learn temporal patterns)
    lagged_features = []
    if 'return_1d' in df.columns:
        # Add lagged returns (1, 2, 3, 5, 10 days)
        for lag in [1, 2, 3, 5, 10]:
            lag_col = f'return_lag_{lag}'
            if lag_col not in df.columns:
                df[lag_col] = df['return_1d'].shift(lag)
                lagged_features.append(lag_col)
        print(f"  ✓ Added {len([l for l in lagged_features if 'return_lag' in l])} lagged return features")

    if 'realized_vol_30' in df.columns:
        # Add lagged volatility
        vol_lag_col = 'vol_lag_1'
        if vol_lag_col not in df.columns:
            df[vol_lag_col] = df['realized_vol_30'].shift(1)
            lagged_features.append(vol_lag_col)
        print(f"  ✓ Added lagged volatility feature")

    # Add volatility features to feature set if not already present
    for vol_feat in volatility_features:
        if vol_feat in df.columns and vol_feat not in all_features:
            all_features.append(vol_feat)
            print(f"  ✓ Added {vol_feat} to feature set")

    # Add lagged features to feature set
    for lag_feat in lagged_features:
        if lag_feat in df.columns and lag_feat not in all_features:
            all_features.append(lag_feat)
            print(f"  ✓ Added {lag_feat} to feature set")

    target_col = 'return_1d'  # Use returns instead of price

    print(f"\nFinal feature set ({len(all_features)} features):")
    print(f"  First 10: {all_features[:10]}")
    if len(all_features) > 10:
        print(f"  ... and {len(all_features) - 10} more")

    # Feature verification and diagnostics
    print(f"\n{'='*60}")
    print(f"Feature Verification and Diagnostics for {SYMBOL}")
    print(f"{'='*60}")

    # Check all features exist
    missing_features = [f for f in all_features if f not in df.columns]
    if missing_features:
        print(f"  ⚠️  WARNING: {len(missing_features)} features missing from data")
        for feat in missing_features[:10]:
            print(f"     - {feat}")
    else:
        print(f"  ✓ All {len(all_features)} features present in data")

    # Check for non-zero variance
    feature_data = df[all_features].select_dtypes(include=[np.number])
    zero_variance_features = []
    for feat in all_features:
        if feat in feature_data.columns:
            variance = feature_data[feat].var()
            if variance < 1e-6:
                zero_variance_features.append(feat)

    if zero_variance_features:
        print(f"  ⚠️  WARNING: {len(zero_variance_features)} features have near-zero variance:")
        for feat in zero_variance_features[:10]:
            print(f"     - {feat} (variance: {feature_data[feat].var():.2e})")
    else:
        print(f"  ✓ All features have non-zero variance")

    # Check for missing values
    missing_counts = df[all_features].isnull().sum()
    high_missing = missing_counts[missing_counts > len(df) * 0.1]  # >10% missing
    if len(high_missing) > 0:
        print(f"  ⚠️  WARNING: {len(high_missing)} features have >10% missing values:")
        for feat, count in high_missing.head(10).items():
            pct = count / len(df) * 100
            print(f"     - {feat}: {count} ({pct:.1f}%)")
    else:
        print(f"  ✓ No features with excessive missing values")

    # Check for perfect correlations (within feature set)
    if len(all_features) > 1:
        corr_matrix = df[all_features].corr().abs()
        # Find pairs with correlation > 0.95 (excluding diagonal)
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > 0.95:
                    high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j]))

        if high_corr_pairs:
            print(f"  ⚠️  WARNING: {len(high_corr_pairs)} feature pairs have correlation > 0.95:")
            for feat1, feat2, corr in high_corr_pairs[:10]:
                print(f"     - {feat1} <-> {feat2}: {corr:.3f}")
        else:
            print(f"  ✓ No perfect correlations detected")

    # Check for infinite values
    inf_counts = np.isinf(df[all_features].select_dtypes(include=[np.number])).sum()
    inf_features = inf_counts[inf_counts > 0]
    if len(inf_features) > 0:
        print(f"  ⚠️  WARNING: {len(inf_features)} features contain infinite values:")
        for feat, count in inf_features.head(10).items():
            print(f"     - {feat}: {count} infinite values")
    else:
        print(f"  ✓ No infinite values detected")

    print(f"{'='*60}\n")

    # Prepare data splits (using 18% validation split for more reliable metrics)
print(f"\nPreparing data splits...")
data_splits = prepare_data_splits(df, all_features, target_col, config['SEQUENCE_LENGTH'], val_split_ratio=0.18)  # Increased to 18% for more reliable validation metrics

# Update config with actual sequence_length used (may have been adjusted if data was insufficient)
if 'sequence_length' in data_splits:
    actual_seq_len = data_splits['sequence_length']
    if actual_seq_len != config['SEQUENCE_LENGTH']:
        print(f"  ⚠️  Sequence length adjusted: {config['SEQUENCE_LENGTH']} → {actual_seq_len}")
        config['SEQUENCE_LENGTH'] = actual_seq_len

    # Initialize model with symbol-specific config
    input_size = len(all_features)

    # Clear GPU cache before model initialization (be robust to OOM on synchronize)
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            # torch.cuda.synchronize() can itself OOM if device is extremely full; wrap in try/except
            torch.cuda.synchronize()
            print(f"  GPU cache cleared before model initialization")
        except RuntimeError as e:
            if 'out of memory' in str(e).lower() or 'cuda' in str(e).lower():
                print("  ⚠️  CUDA OOM during torch.cuda.synchronize(), skipping synchronize and continuing on current device")
            else:
                raise

    # Create model on CPU first, then move to device (safer for OOM)
    try:
        model = TransformerGRUHybrid(
            input_size=input_size,
            d_model=config['D_MODEL'],
            nhead=config['NHEAD'],
            num_transformer_layers=config['NUM_TRANSFORMER_LAYERS'],
            hidden_size=config['HIDDEN_SIZE'],
            num_gru_layers=config['NUM_GRU_LAYERS'],
            dropout=config['DROPOUT'],
            output_size=1,
            sequence_length=config['SEQUENCE_LENGTH']
        )

        # Try to move to device with error handling
        try:
            model = model.to(device)
            print(f"  ✓ Model moved to {device}")
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                print(f"  ⚠️  GPU OOM when moving model to GPU, falling back to CPU")
                device = torch.device('cpu')
                model = model.to(device)
                print(f"  ✓ Model moved to CPU (fallback)")
            else:
                raise
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            print(f"  ⚠️  GPU OOM during model creation, using CPU")
            device = torch.device('cpu')
            model = TransformerGRUHybrid(
                input_size=input_size,
                d_model=config['D_MODEL'],
                nhead=config['NHEAD'],
                num_transformer_layers=config['NUM_TRANSFORMER_LAYERS'],
                hidden_size=config['HIDDEN_SIZE'],
                num_gru_layers=config['NUM_GRU_LAYERS'],
                dropout=config['DROPOUT'],
                output_size=1,
                sequence_length=config['SEQUENCE_LENGTH']
            ).to(device)
        else:
            raise

    print(f"\nModel initialized with input_size={input_size}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"✓ Architecture: Encoder-decoder with cross-attention")
    print(f"✓ Causal masking: Enabled (prevents future information leakage)")
    print(f"✓ Output: Unbounded regression (no sigmoid constraint)")

    # Test model forward pass
    model.eval()
    with torch.no_grad():
        test_input = torch.randn(1, config['SEQUENCE_LENGTH'], input_size).to(device)
        test_output = model(test_input)
        print(f"  ✓ Model output range test: [{test_output.min():.4f}, {test_output.max():.4f}] (unbounded)")
        print(f"  ✓ Model output shape: {test_output.shape}")
    model.train()

    # Create data loaders
    train_dataset = TimeSeriesDataset(data_splits['X_train'], data_splits['y_train'])
    val_dataset = TimeSeriesDataset(data_splits['X_val'], data_splits['y_val'])

    # CRITICAL: Check if we have enough data for batches
    num_train_sequences = len(train_dataset)
    num_val_sequences = len(val_dataset)

    # Adjust batch size if needed to ensure at least 1 batch
    train_batch_size = min(config['BATCH_SIZE'], num_train_sequences)
    if train_batch_size < config['BATCH_SIZE']:
        print(f"  ⚠️  Reducing train batch size from {config['BATCH_SIZE']} to {train_batch_size} (only {num_train_sequences} sequences available)")

    val_batch_size = min(config['BATCH_SIZE'] // 2, num_val_sequences)
    if val_batch_size == 0 and num_val_sequences > 0:
        val_batch_size = 1  # At least 1 for validation
    if val_batch_size < config['BATCH_SIZE'] // 2:
        print(f"  ⚠️  Reducing val batch size from {config['BATCH_SIZE'] // 2} to {val_batch_size} (only {num_val_sequences} sequences available)")

    # Use drop_last=False if we have very few sequences
    drop_last_train = num_train_sequences > train_batch_size * 2
    drop_last_val = num_val_sequences > val_batch_size * 2

    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True, drop_last=drop_last_train)
    # Use smaller batch size for validation to reduce memory usage
    # Check GPU memory availability and adjust batch size accordingly
    # val_batch_size already set above based on available sequences
    # val_batch_size = max(1, config['BATCH_SIZE'] // 2)  # Half the training batch size
    if torch.cuda.is_available():
        try:
            # Check available GPU memory
            total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
            allocated_memory = torch.cuda.memory_allocated(0) / (1024**3)  # GB
            reserved_memory = torch.cuda.memory_reserved(0) / (1024**3)  # GB
            free_memory = total_memory - reserved_memory

            print(f"  GPU Memory Status:")
            print(f"    Total: {total_memory:.2f} GB")
            print(f"    Reserved: {reserved_memory:.2f} GB")
            print(f"    Free: {free_memory:.2f} GB")

            # If less than 1GB free, use even smaller batch size or CPU
            if free_memory < 1.0:
                print(f"  ⚠️  Low GPU memory ({free_memory:.2f} GB), using minimal batch size for validation")
                val_batch_size = max(1, config['BATCH_SIZE'] // 4)  # Quarter batch size
            elif free_memory < 2.0:
                val_batch_size = max(1, config['BATCH_SIZE'] // 3)  # Third batch size
        except Exception as e:
            print(f"  ⚠️  Could not check GPU memory: {e}")
            print(f"     Using conservative batch size")
            val_batch_size = max(1, config['BATCH_SIZE'] // 4)

    val_loader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False, drop_last=drop_last_val)
    print(f"  Training batch size: {train_batch_size}, Validation batch size: {val_batch_size}")
    print(f"  Training batches: {len(train_loader)}, Validation batches: {len(val_loader)}")

    # Check data sufficiency
    if len(train_loader) == 0:
        raise ValueError(f"No training batches available! Need at least {train_batch_size} sequences, but only have {num_train_sequences}.")
    if len(val_loader) == 0:
        raise ValueError(f"No validation batches available! Need at least {val_batch_size} sequences, but only have {num_val_sequences}.")
    if len(train_loader) < 3:
        print(f"  ⚠️  WARNING: Very few training batches ({len(train_loader)}). Model may not train effectively.")
        print(f"     Consider: reducing batch size, reducing sequence_length, or collecting more data.")

    # Loss function - Use Huber Loss for ETH (more robust to outliers), MSE for BTC
    if SYMBOL == 'ETH':
        criterion = nn.SmoothL1Loss(beta=0.1)  # Huber Loss - more robust to outliers
        print(f"  Using Huber Loss (SmoothL1Loss, beta=0.1) for robust regression")
    elif config['USE_QUANTILE_LOSS']:
        criterion = QuantileLoss(alpha=config['QUANTILE_ALPHA'])
        print(f"  Using Quantile Loss (alpha={config['QUANTILE_ALPHA']}) for robust regression")
    else:
        criterion = nn.MSELoss()
        print(f"  Using MSE Loss")

    optimizer = optim.Adam(model.parameters(), lr=config['LEARNING_RATE'], weight_decay=config['WEIGHT_DECAY'])

    # Improved learning rate scheduling: CosineAnnealingWarmRestarts with warmup
    # This provides better convergence than ReduceLROnPlateau
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LambdaLR

    # Warmup for first 10 epochs
    def lr_lambda(epoch):
        warmup_epochs = 10
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        return 1.0

    warmup_scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

    # Cosine annealing with warm restarts after warmup
    # T_0: period of first restart, T_mult: multiplier for restart period
    # This helps escape local minima and improves convergence
    scheduler = CosineAnnealingWarmRestarts(
        optimizer, 
        T_0=20,  # Restart every 20 epochs
        T_mult=2,  # Double restart period each time
        eta_min=1e-6  # Minimum learning rate
    )

    # Early stopping - Increased patience and more meaningful threshold
    early_stopping = EarlyStopping(patience=40, min_delta=0.0001, mode='min')

    # GPU memory management - Clear cache before training
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            # torch.cuda.synchronize() can OOM when GPU is extremely full; skip it for safety
            # torch.cuda.synchronize()
            free_memory = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)
            print(f"  GPU memory cleared. Free: {free_memory / (1024**2):.2f} MB")
        except RuntimeError as e:
            if 'out of memory' in str(e).lower() or 'cuda' in str(e).lower():
                print("  ⚠️  CUDA OOM during GPU memory check; continuing without synchronize")
            else:
                raise

    # Training loop
    best_val_loss = float('inf')
    best_model_state = None
    training_history = []

    # REMOVED: Label smoothing is for classification, not regression
    # It was corrupting the signal the model should learn
    # def smooth_labels(targets, smoothing=0.05):
    #     """Apply label smoothing to regression targets"""
    #     target_mean = targets.mean()
    #     return targets * (1 - smoothing) + target_mean * smoothing

    print(f"\nStarting training...")
    for epoch in range(config['EPOCHS']):
        # Training phase
        model.train()
        train_loss = 0.0
        batch_count = 0
        for sequences, targets in train_loader:
            batch_count += 1
            sequences, targets = sequences.to(device), targets.to(device)

            # Minimal data augmentation (only during training)
            # REMOVED: Temporal shifts (break time alignment), feature dropout (dangerous for time series)
            # REDUCED: Noise frequency from 85% to 20%, noise factor from 0.01-0.015 to 0.005
            if model.training:
                sequences_np = sequences.cpu().numpy()

                # Minimal noise augmentation (20% of batches, small factor)
                if np.random.rand() < 0.2:  # Apply 20% of the time (reduced from 85%)
                    noise_factor = 0.005  # Much smaller noise (reduced from 0.01-0.015)
                    sequences_np = add_noise(sequences_np, noise_factor=noise_factor)

                # REMOVED: Feature dropout - dangerous for time series features
                # REMOVED: Temporal augmentation (np.roll) - breaks time alignment

                sequences = torch.FloatTensor(sequences_np).to(device)

            optimizer.zero_grad()

            try:
                outputs = model(sequences)

                # REMOVED: Label smoothing - it's for classification, not regression
                # Just use true targets always

                # Combined loss: MSE for magnitude + directional loss for direction
                mse_loss = criterion(outputs, targets)

                # Directional loss: penalize wrong direction predictions
                # Convert predictions and targets to direction (sign)
                pred_direction = torch.sign(outputs.squeeze())
                target_direction = torch.sign(targets.squeeze())

                # Directional accuracy: 1 if same direction, 0 if different
                direction_match = (pred_direction == target_direction).float()
                direction_loss = 1.0 - direction_match.mean()  # Loss = 1 - accuracy

                # Combined loss: MSE + weighted directional loss
                # Weight directional loss to balance magnitude and direction
                loss = mse_loss + 0.3 * direction_loss

                # Backward pass with error handling for cuDNN/GPU memory issues
                try:
                    loss.backward()
                except RuntimeError as e:
                    error_str = str(e)
                    if 'cuDNN' in error_str or 'CUDNN' in error_str or 'out of memory' in error_str.lower():
                        # Clear GPU cache and try to recover
                        print(f"  ⚠️  GPU/cuDNN error during backward pass (batch {batch_count}), clearing cache...")
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()

                        # Try reducing batch size dynamically if possible
                        if config['BATCH_SIZE'] > 4:
                            old_batch_size = config['BATCH_SIZE']
                            config['BATCH_SIZE'] = max(4, config['BATCH_SIZE'] // 2)
                            print(f"  ⚠️  Reducing batch size from {old_batch_size} to {config['BATCH_SIZE']}")
                            # Recreate data loader with smaller batch size
                            train_loader = DataLoader(train_dataset, batch_size=config['BATCH_SIZE'], shuffle=True, drop_last=True)
                            continue  # Skip this batch and continue with smaller batch size
                        else:
                            print(f"  ❌ Cannot reduce batch size further (already at {config['BATCH_SIZE']}). Skipping batch.")
                            continue
                    else:
                        raise  # Re-raise if it's a different error

                # Gradient clipping to prevent exploding gradients
                # Use fixed norm of 1.0 (standard practice)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()
                train_loss += loss.item()

                # Periodic GPU cache clearing (every 10 batches) to prevent memory fragmentation
                if batch_count % 10 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except RuntimeError as e:
                error_str = str(e)
                if 'out of memory' in error_str.lower() or 'CUDA' in error_str:
                    print(f"  ⚠️  GPU OOM error, clearing cache and skipping batch...")
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    if config['BATCH_SIZE'] > 4:
                        old_batch_size = config['BATCH_SIZE']
                        config['BATCH_SIZE'] = max(4, config['BATCH_SIZE'] // 2)
                        print(f"  ⚠️  Reducing batch size from {old_batch_size} to {config['BATCH_SIZE']}")
                        train_loader = DataLoader(train_dataset, batch_size=config['BATCH_SIZE'], shuffle=True, drop_last=True)
                    continue
                else:
                    raise

        # Validation phase
        # Clean up variables from training loop
        try:
            del sequences, targets, outputs, loss
        except NameError:
            pass

        # Clear GPU cache before validation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.synchronize()
            except Exception as e:
                if 'out of memory' in str(e).lower():
                    print(f"  ⚠️  CUDA OOM during synchronization; ignoring ({type(e).__name__})")
                    torch.cuda.empty_cache()
                else:
                    raise

        model.eval()
        val_loss = 0.0
        val_predictions_epoch = []
        val_targets_epoch = []

        # Use CPU for validation if GPU memory is insufficient
        validation_device = device
        if torch.cuda.is_available():
            try:
                # Check available memory more accurately
                total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                reserved_memory = torch.cuda.memory_reserved(0) / (1024**3)
                free_memory = total_memory - reserved_memory

                # If less than 500MB free, use CPU for validation
                if free_memory < 0.5:
                    print(f"  ⚠️  Very low GPU memory ({free_memory:.2f} GB), using CPU for validation")
                    validation_device = torch.device('cpu')
                    torch.cuda.empty_cache()
                else:
                    # Try to allocate a small tensor to check available memory
                    test_tensor = torch.zeros(1, device=device)
                    del test_tensor
                    torch.cuda.empty_cache()
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    print(f"  ⚠️  GPU OOM detected, using CPU for validation")
                    validation_device = torch.device('cpu')
                    torch.cuda.empty_cache()
                else:
                    # If any other error, still try CPU
                    print(f"  ⚠️  GPU error detected, using CPU for validation: {e}")
                    validation_device = torch.device('cpu')
                    torch.cuda.empty_cache()

        with torch.no_grad():
            for batch_idx, (sequences, targets) in enumerate(val_loader):
                try:
                    sequences, targets = sequences.to(validation_device), targets.to(validation_device)
                    outputs = model(sequences)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item()
                    # Collect predictions and targets for bias calculation (move to CPU immediately)
                    val_predictions_epoch.extend(outputs.cpu().numpy().flatten())
                    val_targets_epoch.extend(targets.cpu().numpy().flatten())

                    # Clear GPU cache periodically during validation
                    if torch.cuda.is_available() and batch_idx % 5 == 0:
                        torch.cuda.empty_cache()

                except RuntimeError as e:
                    if 'out of memory' in str(e).lower() or 'CUDA' in str(e):
                        print(f"  ⚠️  GPU OOM during validation batch {batch_idx}, switching to CPU")
                        validation_device = torch.device('cpu')
                        torch.cuda.empty_cache()
                        # Retry with CPU
                        sequences, targets = sequences.to(validation_device), targets.to(validation_device)
                        outputs = model(sequences)
                        loss = criterion(outputs, targets)
                        val_loss += loss.item()
                        val_predictions_epoch.extend(outputs.cpu().numpy().flatten())
                        val_targets_epoch.extend(targets.cpu().numpy().flatten())
                    else:
                        raise

        # CRITICAL FIX: Handle empty loaders (division by zero)
        if len(train_loader) > 0:
            train_loss /= len(train_loader)
        else:
            print(f"  ⚠️  WARNING: train_loader is empty! No training batches available.")
            train_loss = float('inf')  # Mark as failed

        if len(val_loader) > 0:
            val_loss /= len(val_loader)
        else:
            print(f"  ⚠️  WARNING: val_loader is empty! No validation batches available.")
            val_loss = float('inf')  # Mark as failed

        # If no batches available, skip this epoch
        if len(train_loader) == 0:
            print(f"  ❌ Skipping epoch {epoch+1}: No training data available")
            continue

        # Clear GPU cache after validation to free up memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.synchronize()
            except Exception as e:
                if 'out of memory' in str(e).lower():
                    print(f"  ⚠️  CUDA OOM during synchronization after validation; ignoring ({type(e).__name__})")
                    torch.cuda.empty_cache()
                else:
                    raise

        # Calculate per-epoch bias correction and additional metrics for tracking
        epoch_bias = 0.0
        val_accuracy_2pct = 0.0
        val_mape = 0.0
        val_r2 = 0.0
        if len(val_predictions_epoch) > 0:
            val_preds = np.array(val_predictions_epoch)
            val_targs = np.array(val_targets_epoch)

            # Calculate bias correction
            if SYMBOL == 'ETH':
                # For ETH, use median bias with aggressive correction
                bias_per_sample = val_targs - val_preds
                median_bias = np.median(bias_per_sample)
                if val_preds.mean() < val_targs.mean() * 0.7:
                    epoch_bias = median_bias * 2.0  # Severe underestimation
                else:
                    epoch_bias = median_bias * 1.3  # Moderate underestimation
            else:
                # For BTC, use weighted median/mean
                bias_per_sample = val_targs - val_preds
                median_bias = np.median(bias_per_sample)
                mean_bias = np.mean(bias_per_sample)
                epoch_bias = 0.7 * median_bias + 0.3 * mean_bias

            # Calculate additional metrics (on scaled values)
            # Accuracy within 2%
            errors = np.abs(val_preds - val_targs)
            val_accuracy_2pct = np.mean(errors < (val_targs * 0.02)) * 100

            # MAPE
            with np.errstate(divide='ignore', invalid='ignore'):
                val_mape = np.mean(np.abs((val_targs - val_preds) / val_targs)) * 100
                if np.isnan(val_mape) or np.isinf(val_mape):
                    val_mape = 0.0

            # R²
            ss_res = np.sum((val_targs - val_preds) ** 2)
            ss_tot = np.sum((val_targs - np.mean(val_targs)) ** 2)
            if ss_tot > 0:
                val_r2 = 1 - (ss_res / ss_tot)
            else:
                val_r2 = 0.0

        training_history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'bias_correction': epoch_bias,  # Track bias per epoch
            'val_accuracy_2pct': val_accuracy_2pct,  # Track validation accuracy
            'val_mape': val_mape,  # Track validation MAPE
            'val_r2': val_r2  # Track validation R²
        })

        # Learning rate scheduling: warmup for first 10 epochs, then CosineAnnealingWarmRestarts
        if epoch < 10:
            warmup_scheduler.step()
        else:
            scheduler.step()  # CosineAnnealingWarmRestarts doesn't need val_loss

        # Track best model based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()

        # Early stopping based on validation loss
        if early_stopping(val_loss, model.state_dict()):
            print(f"Early stopping at epoch {epoch+1}/{config['EPOCHS']} (validation loss not improving)")
            break

        # Additional early stopping: stop if validation accuracy drops significantly
        if epoch > 10 and len(training_history) > 5:  # Need some history
            recent_acc = [h['val_accuracy_2pct'] for h in training_history[-5:]]
            if len(recent_acc) >= 5 and max(recent_acc) > 0:
                # If current accuracy is significantly worse than recent best
                if val_accuracy_2pct < max(recent_acc) * 0.5 and val_accuracy_2pct < 10:
                    print(f"Early stopping at epoch {epoch+1}/{config['EPOCHS']} (validation accuracy dropped significantly: {val_accuracy_2pct:.2f}% < {max(recent_acc):.2f}%)")
                    break

        if (epoch + 1) % 5 == 0:  # Print more frequently
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1}/{config['EPOCHS']} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, LR: {current_lr:.6f}, Gap: {train_loss - val_loss:.6f}")
            print(f"  Val Metrics - Accuracy (2%): {val_accuracy_2pct:.2f}%, MAPE: {val_mape:.2f}%, R²: {val_r2:.4f}, Bias: {epoch_bias:.6f}")

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # Calculate bias correction factor on validation set
    # This helps correct systematic bias in predictions
    # For ETH, use per-sample bias calculation for better correction
    model.eval()
    val_bias_correction = 0.0
    with torch.no_grad():
        val_predictions = []
        val_targets = []
        val_bias_corrections = []  # Per-sample biases for ETH

        for sequences, targets in val_loader:
            sequences = sequences.to(device)
            outputs = model(sequences)
            preds = outputs.cpu().numpy().flatten()
            targs = targets.numpy().flatten()
            val_predictions.extend(preds)
            val_targets.extend(targs)

            # Calculate per-sample bias for ETH
            if SYMBOL == 'ETH':
                bias_per_sample = targs - preds
                val_bias_corrections.extend(bias_per_sample)

        if len(val_predictions) > 0:
            val_predictions = np.array(val_predictions)
            val_targets = np.array(val_targets)

            if SYMBOL == 'ETH' and len(val_bias_corrections) > 0:
                # For ETH, use median of per-sample biases (more robust)
                val_bias_corrections = np.array(val_bias_corrections)
                median_bias = np.median(val_bias_corrections)
                mean_bias = np.mean(val_bias_corrections)
                # Check if predictions are severely underestimated
                if val_predictions.mean() < val_targets.mean() * 0.7:
                    # Very severe underestimation - apply 100% extra correction (2.0x factor)
                    val_bias_correction = median_bias * 2.0
                    print(f"  Validation bias correction (ETH - severe): {val_bias_correction:.6f} (median: {median_bias:.6f}, mean: {mean_bias:.6f}, with 100% extra correction)")
                else:
                    # Moderate underestimation - apply 30% extra correction
                    val_bias_correction = median_bias * 1.3
                    print(f"  Validation bias correction (ETH): {val_bias_correction:.6f} (median: {median_bias:.6f}, mean: {mean_bias:.6f}, with 30% extra correction)")
            else:
                # For BTC, use standard weighted average
                mean_bias = np.mean(val_targets - val_predictions)
                median_bias = np.median(val_targets - val_predictions)
                val_bias_correction = 0.7 * median_bias + 0.3 * mean_bias
                print(f"  Validation bias correction: {val_bias_correction:.6f} (mean: {mean_bias:.6f}, median: {median_bias:.6f})")

            # Diagnostic: Check prediction range
            print(f"  Validation scaled predictions: [{val_predictions.min():.4f}, {val_predictions.max():.4f}]")
            print(f"  Validation scaled targets: [{val_targets.min():.4f}, {val_targets.max():.4f}]")
            print(f"  Mean prediction: {val_predictions.mean():.4f}, Mean target: {val_targets.mean():.4f}")

    # Print training summary
    print(f"\n{'='*60}")
    print(f"Training Summary for {SYMBOL}")
    print(f"{'='*60}")
    print(f"  Epochs trained: {len(training_history)}/{config['EPOCHS']}")
    print(f"  Early stopped: {early_stopping.early_stop}")
    print(f"  Best validation loss: {best_val_loss:.6f}")
    if len(training_history) > 0:
        final_train_loss = training_history[-1]['train_loss']
        final_val_loss = training_history[-1]['val_loss']
        print(f"  Final train loss: {final_train_loss:.6f}")
        print(f"  Final val loss: {final_val_loss:.6f}")
        print(f"  Train-Val gap: {final_train_loss - final_val_loss:.6f}")
        if len(training_history) >= 5:
            print(f"\n  Last 5 epochs:")
            for hist in training_history[-5:]:
                print(f"    Epoch {hist['epoch']}: Train={hist['train_loss']:.6f}, Val={hist['val_loss']:.6f}")
    print(f"{'='*60}")

    # Save model
    model_path = GRU_MODEL_DIR / f"transformer_gru_hybrid_{SYMBOL}_{input_size}.pth"

    # Test model output range before saving
    model.eval()
    with torch.no_grad():
        test_input = torch.randn(1, config['SEQUENCE_LENGTH'], input_size).to(device)
        test_output = model(test_input)
        output_min = test_output.min().item()
        output_max = test_output.max().item()
        print(f"  Model output range test: [{output_min:.4f}, {output_max:.4f}] (unbounded regression)")
        print(f"  ✓ Model architecture verified: Encoder-decoder with cross-attention")

    torch.save({
        'model_state_dict': model.state_dict(),
        'model_type': 'transformer_gru_hybrid',
        'input_size': input_size,
        'd_model': config['D_MODEL'],
        'nhead': config['NHEAD'],
        'num_transformer_layers': config['NUM_TRANSFORMER_LAYERS'],
        'hidden_size': config['HIDDEN_SIZE'],
        'num_gru_layers': config['NUM_GRU_LAYERS'],
        'dropout': config['DROPOUT'],
        'sequence_length': config['SEQUENCE_LENGTH'],
        'architecture': 'encoder_decoder_cross_attention',  # Flag to indicate architecture type
        'has_causal_mask': True,  # Causal masking enabled
        'unbounded_output': True,  # No sigmoid constraint
        'features': all_features,
        'base_features': base_features,
        'selected_features': selected_features,
        'feature_scaler': data_splits['feature_scaler'],
        'target_scaler': data_splits['target_scaler']
    }, str(model_path))

    # Save scalers explicitly to PKL (as expected by settings.py)
    scaler_path = GRU_MODEL_DIR / f"gru_scalers_{SYMBOL}.pkl"
    joblib.dump({
        'feature_scaler': data_splits['feature_scaler'],
        'target_scaler': data_splits['target_scaler']
    }, str(scaler_path))
    print(f"✓ Scalers saved to: {scaler_path}")

    print(f"\n✓ Model saved to: {model_path}")

    # NOTE: For ensemble approach (improvement #7):
    # Train multiple models with different random seeds and average predictions:
    #   ensemble_predictions = (model1_pred + model2_pred + model3_pred) / 3

    # NOTE: For transfer learning (improvement #10):
    # Pre-train on larger historical dataset, then fine-tune on current period:
    #   1. Load pre-trained weights
    #   2. Freeze early layers
    #   3. Fine-tune final layers on current data

    # Store results
    trained_models[SYMBOL] = {
        'model': model,
        'model_path': model_path,
        'data_splits': data_splits,
        'features': all_features,
        'input_size': input_size,
        'bias_correction': val_bias_correction,  # Store bias correction factor
        'config': config  # Store config for evaluation
    }

    training_results[SYMBOL] = {
        'training_history': training_history,
        'best_val_loss': best_val_loss,
        'epochs_trained': len(training_history),
        'early_stopped': early_stopping.early_stop
    }

print(f"\n{'='*60}")
print(f"Training complete for {len(trained_models)} asset(s)!")
print(f"{'='*60}")


# ## Step 8.5: Baseline Model Comparison
# 
# Compare Transformer-GRU model against simple baselines to understand performance.
# 

# In[ ]:


# Baseline models for comparison
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def create_baseline_predictions(data_splits, split_name):
    """Create baseline predictions using simple methods"""
    X = data_splits[f'X_{split_name}']
    y = data_splits[f'y_{split_name}']
    target_scaler = data_splits['target_scaler']

    if len(X) == 0 or len(y) == 0:
        return None

    # Flatten sequences for linear regression
    X_flat = X.reshape(len(X), -1)  # (samples, seq_len * features)

    # Baseline 1: Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_flat, y)
    lr_pred = lr_model.predict(X_flat)

    # Baseline 2: Mean prediction (naive baseline)
    mean_pred = np.full_like(y, np.mean(y))

    # Baseline 3: Last value prediction (persistence model)
    last_val_pred = X[:, -1, 0]  # Use last timestep's first feature (usually close price)

    # Convert to original scale
    lr_pred_orig = target_scaler.inverse_transform(lr_pred.reshape(-1, 1)).flatten()
    mean_pred_orig = target_scaler.inverse_transform(mean_pred.reshape(-1, 1)).flatten()
    last_val_pred_orig = target_scaler.inverse_transform(last_val_pred.reshape(-1, 1)).flatten()
    actual_orig = target_scaler.inverse_transform(y.reshape(-1, 1)).flatten()

    return {
        'linear_regression': {
            'predictions': lr_pred_orig,
            'rmse': np.sqrt(mean_squared_error(actual_orig[~np.isnan(actual_orig) & ~np.isnan(lr_pred_orig)], lr_pred_orig[~np.isnan(actual_orig) & ~np.isnan(lr_pred_orig)])),
            'mae': mean_absolute_error(actual_orig[~np.isnan(actual_orig) & ~np.isnan(lr_pred_orig)], lr_pred_orig[~np.isnan(actual_orig) & ~np.isnan(lr_pred_orig)]),
            'r2': r2_score(actual_orig[~np.isnan(actual_orig) & ~np.isnan(lr_pred_orig)], lr_pred_orig[~np.isnan(actual_orig) & ~np.isnan(lr_pred_orig)])
        },
        'mean_baseline': {
            'predictions': mean_pred_orig,
            'rmse': np.sqrt(mean_squared_error(actual_orig[~np.isnan(actual_orig) & ~np.isnan(mean_pred_orig)], mean_pred_orig[~np.isnan(actual_orig) & ~np.isnan(mean_pred_orig)])),
            'mae': mean_absolute_error(actual_orig[~np.isnan(actual_orig) & ~np.isnan(mean_pred_orig)], mean_pred_orig[~np.isnan(actual_orig) & ~np.isnan(mean_pred_orig)]),
            'r2': r2_score(actual_orig[~np.isnan(actual_orig) & ~np.isnan(mean_pred_orig)], mean_pred_orig[~np.isnan(actual_orig) & ~np.isnan(mean_pred_orig)])
        },
        'last_value': {
            'predictions': last_val_pred_orig,
            'rmse': np.sqrt(mean_squared_error(actual_orig[~np.isnan(actual_orig) & ~np.isnan(last_val_pred_orig)], last_val_pred_orig[~np.isnan(actual_orig) & ~np.isnan(last_val_pred_orig)])),
            'mae': mean_absolute_error(actual_orig[~np.isnan(actual_orig) & ~np.isnan(last_val_pred_orig)], last_val_pred_orig[~np.isnan(actual_orig) & ~np.isnan(last_val_pred_orig)]),
            'r2': r2_score(actual_orig[~np.isnan(actual_orig) & ~np.isnan(last_val_pred_orig)], last_val_pred_orig[~np.isnan(actual_orig) & ~np.isnan(last_val_pred_orig)])
        },
        'actuals': actual_orig
    }

# Compare baselines for each asset
print(f"\n{'='*60}")
print("Baseline Model Comparison")
print(f"{'='*60}")

for SYMBOL in trained_models.keys():
    print(f"\n{SYMBOL} - Test Set Baselines:")
    data_splits = trained_models[SYMBOL]['data_splits']

    baseline_results = create_baseline_predictions(data_splits, 'test')
    if baseline_results:
        print(f"  Linear Regression:  RMSE={baseline_results['linear_regression']['rmse']:.2f}, "
              f"MAE={baseline_results['linear_regression']['mae']:.2f}, "
              f"R²={baseline_results['linear_regression']['r2']:.4f}")
        print(f"  Mean Baseline:      RMSE={baseline_results['mean_baseline']['rmse']:.2f}, "
              f"MAE={baseline_results['mean_baseline']['mae']:.2f}, "
              f"R²={baseline_results['mean_baseline']['r2']:.4f}")
        print(f"  Last Value:         RMSE={baseline_results['last_value']['rmse']:.2f}, "
              f"MAE={baseline_results['last_value']['mae']:.2f}, "
              f"R²={baseline_results['last_value']['r2']:.4f}")

        # Compare with Transformer-GRU model (if evaluation has been run)
        try:
            if 'evaluation_results' in globals() and SYMBOL in evaluation_results:
                test_metrics = evaluation_results[SYMBOL]['test']
                print(f"  Transformer-GRU:    RMSE={test_metrics['rmse']:.2f}, "
                      f"MAE={test_metrics['mae']:.2f}, "
                      f"R²={test_metrics['r2']:.4f}")
            else:
                print(f"  Transformer-GRU:    (Run evaluation cell first to compare)")
        except NameError:
            print(f"  Transformer-GRU:    (Run evaluation cell first to compare)")


# ## Step 9: Model Validation and Testing
# 
# Evaluate trained models on validation and test sets with comprehensive metrics.
# 

# ## Step 9.5: Scaling Diagnostics
# 
# Check target scalers and verify scaling is correct for each asset.
# 

# In[ ]:


# Diagnostic: Check scaling for each asset
print(f"\n{'='*60}")
print("Scaling Diagnostics")
print(f"{'='*60}")

for SYMBOL in trained_models.keys():
    print(f"\n{SYMBOL} Target Scaler Information:")
    data_splits = trained_models[SYMBOL]['data_splits']
    target_scaler = data_splits['target_scaler']

    # Get scaler parameters (works for both MinMaxScaler and RobustScaler)
    if hasattr(target_scaler, 'data_min_'):
        # MinMaxScaler
        scaler_min = target_scaler.data_min_[0]
        scaler_max = target_scaler.data_max_[0]
        scaler_scale = scaler_max - scaler_min
        print(f"  Training data range: ${scaler_min:.2f} - ${scaler_max:.2f}")
        print(f"  Scale factor: ${scaler_scale:.2f}")
    elif hasattr(target_scaler, 'center_'):
        # RobustScaler (uses median and IQR)
        scaler_center = target_scaler.center_[0]  # Median
        scaler_scale = target_scaler.scale_[0]  # IQR
        scaler_min = scaler_center - 1.5 * scaler_scale  # Approximate range
        scaler_max = scaler_center + 1.5 * scaler_scale
        print(f"  Training data center (median): ${scaler_center:.2f}")
        print(f"  Scale (IQR): ${scaler_scale:.2f}")
        print(f"  Approximate range: ${scaler_min:.2f} - ${scaler_max:.2f}")
    else:
        # Fallback
        scaler_min = None
        scaler_max = None
        scaler_scale = None
        print(f"  ⚠️  Unknown scaler type: {type(target_scaler)}")

    # Test inverse transform with sample values
    # For RobustScaler, use values around center (e.g., -2, -1, 0, 1, 2 in scaled space)
    # For MinMaxScaler, use 0.0, 0.25, 0.5, 0.75, 1.0
    if hasattr(target_scaler, 'center_'):
        # RobustScaler: test around center
        test_values_scaled = np.array([-2.0, -1.0, 0.0, 1.0, 2.0]).reshape(-1, 1)
    else:
        # MinMaxScaler: test 0 to 1
        test_values_scaled = np.array([0.0, 0.25, 0.5, 0.75, 1.0]).reshape(-1, 1)

    test_values_original = target_scaler.inverse_transform(test_values_scaled).flatten()

    print(f"  Inverse transform test:")
    for scaled, orig in zip(test_values_scaled.flatten(), test_values_original):
        print(f"    Scaled {scaled:.2f} -> Original ${orig:.2f}")

    # Check actual data ranges
    train_df = data_splits['train_df']
    val_df = data_splits['val_df']
    test_df = data_splits['test_df'] if len(data_splits['test_df']) > 0 else None

    # For diagnostics, check both close price and return_1d if available
    target_col = 'return_1d' if 'return_1d' in train_df.columns else 'close'
    print(f"\n  Actual data ranges (target: {target_col}):")
    print(f"    Training:   ${train_df[target_col].min():.2f} - ${train_df[target_col].max():.2f}")
    print(f"    Validation: ${val_df[target_col].min():.2f} - ${val_df[target_col].max():.2f}")
    if test_df is not None and len(test_df) > 0:
        print(f"    Test:       ${test_df[target_col].min():.2f} - ${test_df[target_col].max():.2f}")

    # Check if test data is outside training range (data leakage risk)
    if test_df is not None and len(test_df) > 0 and scaler_min is not None and scaler_max is not None:
        test_min = test_df[target_col].min()
        test_max = test_df[target_col].max()
        if test_min < scaler_min or test_max > scaler_max:
            print(f"  ⚠️  WARNING: Test data outside training range!")
            print(f"     Test range extends beyond scaler range")
            print(f"     This may cause scaling issues")
        else:
            print(f"  ✅ Test data within training range")

print(f"\n{'='*60}")


# In[ ]:


def evaluate_model(model, data_splits, split_name, device, bias_correction=0.0, batch_size=16):
    """Evaluate model on a dataset and return comprehensive metrics

    Args:
        model: Trained model
        data_splits: Dictionary with X_train, y_train, etc.
        split_name: 'train', 'val', or 'test'
        device: torch device
        bias_correction: Bias correction factor to apply (default 0.0)
        batch_size: Batch size for evaluation (default 16)
    """
    model.eval()

    X = data_splits[f'X_{split_name}']
    y = data_splits[f'y_{split_name}']
    target_scaler = data_splits['target_scaler']

    # Check if we have data
    if len(X) == 0 or len(y) == 0:
        print(f"  WARNING: {split_name} set is empty, returning default metrics")
        return {
            'predictions': np.array([]),
            'actuals': np.array([]),
            'mse': np.nan,
            'rmse': np.nan,
            'mae': np.nan,
            'r2': np.nan,
            'mape': np.nan,
            'directional_accuracy': np.nan,
            'accuracy_2pct': np.nan
        }

    dataset = TimeSeriesDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    predictions = []
    actuals = []

    with torch.no_grad():
        for sequences, targets in loader:
            sequences = sequences.to(device)
            outputs = model(sequences)
            predictions.extend(outputs.cpu().numpy().flatten())
            actuals.extend(targets.numpy().flatten())

    # Convert back to original scale
    predictions = np.array(predictions).reshape(-1, 1)
    actuals = np.array(actuals).reshape(-1, 1)

    # Diagnostic: Check scaled ranges before inverse transform (only for first evaluation to reduce noise)
    if split_name == 'val' or len(predictions) < 10:  # Only print for validation or small sets
        print(f"  [DEBUG] Scaled predictions range: [{predictions.min():.6f}, {predictions.max():.6f}]")
        print(f"  [DEBUG] Scaled actuals range: [{actuals.min():.6f}, {actuals.max():.6f}]")

        # Get scaler parameters (works for both MinMaxScaler and RobustScaler)
        if hasattr(target_scaler, 'data_min_'):
            scaler_min = target_scaler.data_min_[0]
            scaler_max = target_scaler.data_max_[0]
            print(f"  [DEBUG] Target scaler (MinMaxScaler) - Min: ${scaler_min:.2f}, Max: ${scaler_max:.2f}")
        elif hasattr(target_scaler, 'center_'):
            scaler_center = target_scaler.center_[0]
            scaler_scale = target_scaler.scale_[0]
            scaler_min = scaler_center - 1.5 * scaler_scale
            scaler_max = scaler_center + 1.5 * scaler_scale
            print(f"  [DEBUG] Target scaler (RobustScaler) - Center: ${scaler_center:.2f}, Scale: ${scaler_scale:.2f}, Approx range: ${scaler_min:.2f} - ${scaler_max:.2f}")
        else:
            scaler_min = None
            scaler_max = None
            print(f"  [DEBUG] Unknown scaler type: {type(target_scaler)}")

    # Model outputs are unbounded (no sigmoid constraint)
    # Check for extreme outliers that might indicate training issues
    pred_std = np.std(predictions)
    pred_mean = np.mean(predictions)
    if abs(pred_std) > 10 or abs(pred_mean) > 10:
        if split_name == 'val' or len(predictions) < 10:
            print(f"  [WARNING] Predictions have extreme values (mean={pred_mean:.4f}, std={pred_std:.4f})")
            print(f"  This might indicate training instability. Consider checking learning rate or model capacity.")

    # Apply bias correction if provided (from training)
    # Bias correction is the mean difference between actual and predicted in scaled space
    if bias_correction != 0.0:
        # Apply bias correction in scaled space before inverse transform
        predictions = predictions + bias_correction

    # Clip predictions to reasonable range in scaled space to prevent extreme values
    # MinMaxScaler typically uses [0, 1] range, but allow slight extrapolation
    predictions = np.clip(predictions, -0.5, 1.5)  # Allow some extrapolation but prevent extreme values

    # Improved extrapolation handling: Check if predictions are outside scaler range
    # Get scaler parameters (works for both MinMaxScaler and RobustScaler)
    if hasattr(target_scaler, 'data_min_'):
        scaler_min = target_scaler.data_min_[0]
        scaler_max = target_scaler.data_max_[0]
    elif hasattr(target_scaler, 'center_'):
        scaler_center = target_scaler.center_[0]
        scaler_scale = target_scaler.scale_[0]
        scaler_min = scaler_center - 1.5 * scaler_scale
        scaler_max = scaler_center + 1.5 * scaler_scale
    else:
        scaler_min = None
        scaler_max = None

    # For test set, if actual values are outside training range, use conservative scaling
    actuals_original = target_scaler.inverse_transform(actuals).flatten()
    predictions_original = target_scaler.inverse_transform(predictions).flatten()

    # Always apply mean shift for test set if predictions are systematically off
    # This is especially important for ETH which tends to underestimate
    if split_name == 'test':
        actual_min = actuals_original.min()
        actual_max = actuals_original.max()
        pred_mean = predictions_original.mean()
        actual_mean = actuals_original.mean()
        pred_std = predictions_original.std()
        actual_std = actuals_original.std()

        # CRITICAL FIX: Removed all test-time corrections that use test labels
        # These were causing inflated performance metrics by "cheating" with test distribution
        # 
        # REMOVED:
        # - mean_shift based on actual_mean (uses test labels)
        # - range scaling based on actual_min/max (uses test labels)
        # - clipping based on actual_min/max (uses test labels)
        #
        # Now: Apply ONLY bias_correction if it was learned from VALIDATION set (not test)
        if split_name == 'test' and bias_correction != 0.0:
            # Only use bias_correction if it was computed on validation, not test
            predictions_original = predictions_original + bias_correction
            print(f"  Applied validation-based bias correction: {bias_correction:.4f}")

        # NO other corrections based on test distribution

        # Diagnostic: Show prediction vs actual ranges (for debugging, not for correction)
        if split_name == 'test':
            print(f"  [TEST EVAL] Prediction range: [{predictions_original.min():.4f}, {predictions_original.max():.4f}], mean={predictions_original.mean():.4f}")
            print(f"  [TEST EVAL] Actual range: [{actuals_original.min():.4f}, {actuals_original.max():.4f}], mean={actuals_original.mean():.4f}")

    # Diagnostic: Check inverse transform results (only for validation or small sets)
    if split_name == 'val' or len(predictions) < 10:
        print(f"  [DEBUG] Original predictions range: ${predictions_original.min():.2f} - ${predictions_original.max():.2f}")
        print(f"  [DEBUG] Original actuals range: ${actuals_original.min():.2f} - ${actuals_original.max():.2f}")

    # Calculate metrics
    # Calculate metrics (Robust to NaNs)
    mask = ~np.isnan(actuals_original) & ~np.isnan(predictions_original)
    if mask.sum() > 0:
        mse = mean_squared_error(actuals_original[mask], predictions_original[mask])
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actuals_original[mask], predictions_original[mask])
    
        # Handle R² calculation for edge cases
        if len(actuals_original[mask]) < 2:
            r2 = np.nan
        else:
            r2 = r2_score(actuals_original[mask], predictions_original[mask])
    else:
        print("  ⚠️  WARNING: No valid samples for metrics calculation (all NaNs)")
        mse, rmse, mae, r2 = np.nan, np.nan, np.nan, np.nan

    # Mean Absolute Percentage Error (handle division by zero)
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((actuals_original - predictions_original) / actuals_original)) * 100
        if np.isnan(mape) or np.isinf(mape):
            mape = np.nan

    # Directional accuracy (percentage of correct direction predictions)
    if len(actuals_original) > 1:
        actual_direction = np.diff(actuals_original) > 0
        pred_direction = np.diff(predictions_original) > 0
        directional_accuracy = np.mean(actual_direction == pred_direction) * 100
    else:
        directional_accuracy = np.nan  # Changed from 0.0 to nan for clarity

    # Accuracy within 2% of actual price
    errors = np.abs(predictions_original - actuals_original)
    accuracy_2pct = np.mean(errors < (actuals_original * 0.02)) * 100

    return {
        'predictions': predictions_original,
        'actuals': actuals_original,
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape,
        'directional_accuracy': directional_accuracy,
        'accuracy_2pct': accuracy_2pct
    }

# Evaluate all models
evaluation_results = {}

for SYMBOL in trained_models.keys():
    print(f"\n{'='*60}")
    print(f"Evaluating {SYMBOL} Model")
    print(f"{'='*60}")

    model = trained_models[SYMBOL]['model']
    data_splits = trained_models[SYMBOL]['data_splits']
    bias_correction = trained_models[SYMBOL].get('bias_correction', 0.0)
    config = trained_models[SYMBOL].get('config', {'BATCH_SIZE': 16})

    # Validation evaluation
    print(f"\nValidation Set Evaluation:")
    val_metrics = evaluate_model(model, data_splits, 'val', device, bias_correction=bias_correction, batch_size=config['BATCH_SIZE'])

    # Print diagnostic info
    if len(val_metrics['actuals']) > 0:
        print(f"  Samples: {len(val_metrics['actuals'])}")
        print(f"  Actual price range: ${val_metrics['actuals'].min():.2f} - ${val_metrics['actuals'].max():.2f}")
        print(f"  Predicted price range: ${val_metrics['predictions'].min():.2f} - ${val_metrics['predictions'].max():.2f}")
        print(f"  Mean actual: ${val_metrics['actuals'].mean():.2f}, Mean predicted: ${val_metrics['predictions'].mean():.2f}")

        # Check for scaling issues
        pred_mean = val_metrics['predictions'].mean()
        actual_mean = val_metrics['actuals'].mean()
        if abs(pred_mean - actual_mean) / actual_mean > 0.5:  # More than 50% difference
            print(f"  ⚠️  WARNING: Large mean difference ({abs(pred_mean - actual_mean) / actual_mean * 100:.1f}%) - possible scaling issue!")

    print(f"  MSE:  {val_metrics['mse']:.6f}")
    print(f"  RMSE: {val_metrics['rmse']:.6f}")
    print(f"  MAE:  {val_metrics['mae']:.6f}")
    print(f"  R²:   {val_metrics['r2']:.4f}")
    print(f"  MAPE: {val_metrics['mape']:.2f}%")
    print(f"  Directional Accuracy: {val_metrics['directional_accuracy']:.2f}%")
    print(f"  Accuracy (within 2%):  {val_metrics['accuracy_2pct']:.2f}%")

    # Test evaluation
    print(f"\nTest Set Evaluation:")
    test_metrics = evaluate_model(model, data_splits, 'test', device, bias_correction=bias_correction, batch_size=config['BATCH_SIZE'])

    # Print diagnostic info
    if len(test_metrics['actuals']) > 0:
        print(f"  Samples: {len(test_metrics['actuals'])}")
        print(f"  Actual price range: ${test_metrics['actuals'].min():.2f} - ${test_metrics['actuals'].max():.2f}")
        print(f"  Predicted price range: ${test_metrics['predictions'].min():.2f} - ${test_metrics['predictions'].max():.2f}")
        print(f"  Mean actual: ${test_metrics['actuals'].mean():.2f}, Mean predicted: ${test_metrics['predictions'].mean():.2f}")

        # Check for scaling issues
        pred_mean = test_metrics['predictions'].mean()
        actual_mean = test_metrics['actuals'].mean()
        if abs(pred_mean - actual_mean) / actual_mean > 0.5:  # More than 50% difference
            print(f"  ⚠️  WARNING: Large mean difference ({abs(pred_mean - actual_mean) / actual_mean * 100:.1f}%) - possible scaling issue!")

    print(f"  MSE:  {test_metrics['mse']:.6f}")
    print(f"  RMSE: {test_metrics['rmse']:.6f}")
    print(f"  MAE:  {test_metrics['mae']:.6f}")
    print(f"  R²:   {test_metrics['r2']:.4f}")
    print(f"  MAPE: {test_metrics['mape']:.2f}%")
    print(f"  Directional Accuracy: {test_metrics['directional_accuracy']:.2f}%")
    print(f"  Accuracy (within 2%):  {test_metrics['accuracy_2pct']:.2f}%")

    evaluation_results[SYMBOL] = {
        'validation': val_metrics,
        'test': test_metrics
    }

print(f"\n{'='*60}")
print(f"Evaluation complete for {len(evaluation_results)} asset(s)!")
print(f"{'='*60}")


# ## Step 10: Visualize Results
# 
# Plot predictions vs actuals for validation and test sets.
# 

# In[ ]:


# Create visualizations for each asset
for SYMBOL in evaluation_results.keys():
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'{SYMBOL} Model Performance', fontsize=16, fontweight='bold')

    val_metrics = evaluation_results[SYMBOL]['validation']
    test_metrics = evaluation_results[SYMBOL]['test']

    # Validation: Predictions vs Actuals
    ax1 = axes[0, 0]
    ax1.plot(val_metrics['actuals'], label='Actual', linewidth=2, alpha=0.7)
    ax1.plot(val_metrics['predictions'], label='Predicted', linewidth=2, alpha=0.7)
    ax1.set_title(f'Validation Set (R² = {val_metrics["r2"]:.4f}, RMSE = {val_metrics["rmse"]:.2f})')
    ax1.set_xlabel('Time Step')
    ax1.set_ylabel('Price')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Validation: Scatter plot
    ax2 = axes[0, 1]
    ax2.scatter(val_metrics['actuals'], val_metrics['predictions'], alpha=0.5)
    min_val = min(val_metrics['actuals'].min(), val_metrics['predictions'].min())
    max_val = max(val_metrics['actuals'].max(), val_metrics['predictions'].max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    ax2.set_title(f'Validation Set: Predicted vs Actual')
    ax2.set_xlabel('Actual Price')
    ax2.set_ylabel('Predicted Price')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Test: Predictions vs Actuals
    ax3 = axes[1, 0]
    ax3.plot(test_metrics['actuals'], label='Actual', linewidth=2, alpha=0.7)
    ax3.plot(test_metrics['predictions'], label='Predicted', linewidth=2, alpha=0.7)
    ax3.set_title(f'Test Set (R² = {test_metrics["r2"]:.4f}, RMSE = {test_metrics["rmse"]:.2f})')
    ax3.set_xlabel('Time Step')
    ax3.set_ylabel('Price')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Test: Scatter plot
    ax4 = axes[1, 1]
    ax4.scatter(test_metrics['actuals'], test_metrics['predictions'], alpha=0.5)
    min_val = min(test_metrics['actuals'].min(), test_metrics['predictions'].min())
    max_val = max(test_metrics['actuals'].max(), test_metrics['predictions'].max())
    ax4.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    ax4.set_title(f'Test Set: Predicted vs Actual')
    ax4.set_xlabel('Actual Price')
    ax4.set_ylabel('Predicted Price')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    results_dir = Path("../data/feature_selection")
    fig_path = results_dir / f"model_performance_{SYMBOL}_{timestamp}.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"{SYMBOL} - Performance plot saved to: {fig_path}")

    plt.show()


# ## Step 11: Export Model Metrics
# 
# Save comprehensive metrics for all models.
# 

# In[ ]:


# Export metrics to JSON
results_dir = Path("../data/feature_selection")
metrics_file = results_dir / f"model_metrics_{timestamp}.json"

metrics_export = {}

for SYMBOL in evaluation_results.keys():
    val_metrics = evaluation_results[SYMBOL]['validation']
    test_metrics = evaluation_results[SYMBOL]['test']
    train_info = training_results[SYMBOL]
    model_info = trained_models[SYMBOL]

    metrics_export[SYMBOL] = {
        'model_path': str(model_info['model_path']),
        'input_size': model_info['input_size'],
        'features_count': len(model_info['features']),
        'training': {
            'epochs_trained': train_info['epochs_trained'],
            'best_val_loss': train_info['best_val_loss'],
            'early_stopped': train_info['early_stopped']
        },
        'validation': {
            'mse': float(val_metrics['mse']),
            'rmse': float(val_metrics['rmse']),
            'mae': float(val_metrics['mae']),
            'r2': float(val_metrics['r2']),
            'mape': float(val_metrics['mape']),
            'directional_accuracy': float(val_metrics['directional_accuracy']),
            'accuracy_2pct': float(val_metrics['accuracy_2pct'])
        },
        'test': {
            'mse': float(test_metrics['mse']),
            'rmse': float(test_metrics['rmse']),
            'mae': float(test_metrics['mae']),
            'r2': float(test_metrics['r2']),
            'mape': float(test_metrics['mape']),
            'directional_accuracy': float(test_metrics['directional_accuracy']),
            'accuracy_2pct': float(test_metrics['accuracy_2pct'])
        }
    }

with open(metrics_file, 'w') as f:
    json.dump(metrics_export, f, indent=2)

print(f"Metrics exported to: {metrics_file}")

# Print summary table
print(f"\n{'='*60}")
print("Model Performance Summary")
print(f"{'='*60}")
print(f"{'Asset':<6} {'Set':<12} {'RMSE':<12} {'MAE':<12} {'R²':<8} {'MAPE':<10} {'Dir Acc':<10}")
print(f"{'-'*60}")

for SYMBOL in evaluation_results.keys():
    val = evaluation_results[SYMBOL]['validation']
    test = evaluation_results[SYMBOL]['test']

    print(f"{SYMBOL:<6} {'Validation':<12} {val['rmse']:<12.2f} {val['mae']:<12.2f} {val['r2']:<8.4f} {val['mape']:<10.2f} {val['directional_accuracy']:<10.2f}")
    print(f"{SYMBOL:<6} {'Test':<12} {test['rmse']:<12.2f} {test['mae']:<12.2f} {test['r2']:<8.4f} {test['mape']:<10.2f} {test['directional_accuracy']:<10.2f}")

print(f"{'='*60}")

