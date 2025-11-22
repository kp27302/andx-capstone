# Data Directory Structure

This directory contains all generated data files for the ANDX Intelligence Layer trading system.

## ⚠️ Important Notes

- **This directory is NOT tracked in Git** (excluded via `.gitignore`)
- **Data files are generated automatically** by the system during runtime
- **Total size: ~343MB** (as of latest update)
- **File count: ~1,339 files**

## Directory Structure

```
data/
├── raw/              # Raw market and on-chain data (Parquet format)
│   ├── market/       # Market data (OHLCV, technical indicators)
│   └── onchain/      # On-chain metrics (partitioned by asset/date)
│       ├── asset=BTC_USDT/
│       └── asset=ETH_USDT/
├── processed/        # Processed/cleaned data ready for training
├── features/         # Engineered features for ML models
├── models/           # Trained model checkpoints (.pth, .pkl)
├── memory/           # Mem0 memory storage (user context)
└── trades/           # Trading history and execution logs
```

## Data Formats

### Raw Data (Parquet)
- **Format**: Apache Parquet (columnar storage)
- **Partitioning**: Hive-style partitioning by asset, year, month, day
- **Example**: `data/raw/onchain/asset=BTC_USDT/year=2025/month=06/day=01.parquet`
- **Size**: ~262KB per daily file

### Market Data
- Hourly OHLCV data
- Technical indicators (SMA, RSI, MACD, Bollinger Bands, ATR, Volume SMA)
- Stored in: `data/raw/market/{symbol}/`

### On-Chain Data
- Second-level on-chain metrics aggregated to hourly
- Metrics: transaction volume, active addresses, hash rate, etc.
- Partitioned by: `asset/{year}/{month}/day={day}.parquet`

## Data Collection

Data is automatically collected by:
- **Market Agent**: Fetches market data from LiveCoinWatch API
- **On-Chain Agent**: Collects blockchain metrics
- **Background Tasks**: Continuous hourly updates

## Data Usage

### For Training
- GRU models use data from `data/raw/` and `data/processed/`
- Feature engineering creates files in `data/features/`
- Models are saved to `data/models/`

### For Inference
- Live data is fetched via API and cached in Redis
- Historical data is loaded from Parquet files
- User context stored in `data/memory/`

## Regenerating Data

If you need to regenerate data:

```bash
# Collect market data
python backend/scripts/collect_data.py --symbol BTC --hours 720

# Collect on-chain data
python backend/scripts/collect_data.py --symbol BTC --type onchain

# Process and prepare for training
python backend/scripts/train_models.py --prepare-data
```

## Storage Considerations

- **Parquet format**: Efficient compression (~10x smaller than CSV)
- **Partitioning**: Enables efficient querying by date/asset
- **Cleanup**: Old data can be archived or deleted as needed
- **Backup**: Consider backing up `data/models/` (trained models)

## Notes

- Data files are generated at runtime and should not be committed to Git
- The system will automatically create necessary directories
- Ensure sufficient disk space for data collection (recommended: 5GB+)

