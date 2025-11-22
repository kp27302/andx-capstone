# Data Raw Directory Structure Analysis

## 📁 Directory Structure Overview

The `/home/ubuntu/Xore/backend/data/raw` directory contains cryptocurrency market and on-chain data organized in two different structures:

### **Structure 1: Partitioned (Hive-Style)**
Used for organized, partitioned storage by asset, year, and month.

### **Structure 2: Simple (Flat)**
Used for hourly data collection with timestamped filenames.

---

## 📊 Complete Directory Tree

```
/home/ubuntu/Xore/backend/data/raw/
├── market/
│   ├── asset=BTC_USDT/              # Partitioned structure for BTC
│   │   └── year=2025/
│   │       ├── month=01/
│   │       ├── month=02/
│   │       ├── month=03/
│   │       ├── month=04/
│   │       ├── month=05/
│   │       ├── month=06/
│   │       ├── month=07/
│   │       ├── month=08/
│   │       ├── month=09/
│   │       ├── month=10/
│   │       └── month=11/
│   ├── asset=ETH_USDT/              # Partitioned structure for ETH
│   │   └── year=2025/
│   │       ├── month=01/
│   │       ├── month=02/
│   │       ├── month=03/
│   │       ├── month=04/
│   │       ├── month=05/
│   │       ├── month=06/
│   │       ├── month=07/
│   │       ├── month=08/
│   │       ├── month=09/
│   │       ├── month=10/
│   │       └── month=11/
│   ├── btc/                         # Simple structure for BTC hourly data
│   │   └── btc_hourly_YYYYMMDD_HHMMSS.parquet (40+ files)
│   └── eth/                         # Simple structure for ETH hourly data
│       └── eth_hourly_YYYYMMDD_HHMMSS.parquet (40+ files)
│
├── onchain/
│   ├── asset=BTC_USDT/              # Partitioned structure for BTC on-chain
│   │   └── year=2025/
│   │       ├── month=01/
│   │       ├── month=02/
│   │       ├── month=03/
│   │       ├── month=04/
│   │       ├── month=05/
│   │       ├── month=06/
│   │       │   └── day=XX.parquet (daily files)
│   │       ├── month=07/
│   │       ├── month=08/
│   │       ├── month=09/
│   │       ├── month=10/
│   │       └── month=11/
│   └── asset=ETH_USDT/              # Partitioned structure for ETH on-chain
│       └── year=2025/
│           ├── month=01/
│           ├── month=02/
│           ├── month=03/
│           ├── month=04/
│           ├── month=05/
│           ├── month=06/
│           │   └── day=XX.parquet (daily files)
│           ├── month=07/
│           ├── month=08/
│           ├── month=09/
│           ├── month=10/
│           └── month=11/
│
└── news/
    └── 2025/                        # News data (currently empty)
```

---

## 📋 Data Structure Details

### **1. Market Data**

#### **Partitioned Structure** (`market/asset={SYMBOL}/year={YEAR}/month={MONTH}/`)
- **Purpose**: Organized monthly partitions
- **Format**: Hive-style partitioning
- **Assets**: BTC_USDT, ETH_USDT
- **Time Range**: 2025, months 01-11
- **Status**: Directories exist, files may be in subdirectories

#### **Simple Structure** (`market/{symbol}/`)
- **Purpose**: Hourly data collection
- **Format**: Timestamped parquet files
- **Naming**: `{symbol}_hourly_YYYYMMDD_HHMMSS.parquet`
- **Examples**:
  - `btc_hourly_20251122_052337.parquet`
  - `eth_hourly_20251122_052411.parquet`
- **File Count**: ~40+ files per symbol
- **File Size**: ~7-14 KB per file
- **Total Size**: ~600 KB per symbol directory

**Market Data Schema** (from sample file):
- **Index**: DatetimeIndex (time-series)
- **Columns**: Likely includes OHLCV (Open, High, Low, Close, Volume)
- **Format**: Parquet (columnar storage)
- **Frequency**: Hourly data

### **2. On-Chain Data**

#### **Partitioned Structure** (`onchain/asset={SYMBOL}/year={YEAR}/month={MONTH}/`)
- **Purpose**: Organized monthly partitions with daily files
- **Format**: Hive-style partitioning
- **Assets**: BTC_USDT, ETH_USDT
- **Time Range**: 2025, months 01-11
- **File Naming**: `day=XX.parquet` (daily granularity)
- **Examples**:
  - `day=01.parquet`
  - `day=11.parquet`
  - `day=30.parquet`

**On-Chain Data Schema** (from sample file):
- **Index**: DatetimeIndex (time-series)
- **Columns**: Likely includes:
  - Network hash rate
  - Active addresses
  - Transaction volumes
  - Mining difficulty
  - Exchange flows
  - Other blockchain metrics
- **Format**: Parquet (columnar storage)
- **Frequency**: Daily data

### **3. News Data**

#### **Structure** (`news/{YEAR}/`)
- **Purpose**: News articles and sentiment data
- **Format**: Organized by year
- **Current Status**: Directory exists but appears empty
- **Expected Content**: News articles, sentiment scores

---

## 🔍 Key Observations

### **Dual Storage Patterns**

1. **Partitioned Structure** (Hive-style):
   - Used for organized, queryable data
   - Partitioned by: `asset` → `year` → `month` → `day` (for on-chain)
   - Benefits: Easy filtering, efficient querying
   - Format: `asset=BTC_USDT/year=2025/month=06/day=11.parquet`

2. **Simple Structure** (Flat):
   - Used for hourly data collection
   - Timestamped filenames for easy sorting
   - Benefits: Simple file management, chronological order
   - Format: `{symbol}_hourly_YYYYMMDD_HHMMSS.parquet`

### **Data Granularity**

- **Market Data**: Hourly (in simple structure)
- **On-Chain Data**: Daily (in partitioned structure)
- **News Data**: Not yet populated

### **File Organization**

- **Total Parquet Files**: 78+ files
- **Market Data**: ~80 files (40 BTC + 40 ETH hourly files)
- **On-Chain Data**: Daily files in partitioned structure
- **Storage**: Efficient Parquet format (columnar, compressed)

---

## 🔧 Integration with GRU Training System

### **How Data is Loaded**

The GRU training system uses `ParquetStorage` utility to load data:

```python
from app.utils.parquet_storage import ParquetStorage

storage = ParquetStorage()

# Load market data
market_df = storage.load_market_data("BTC", "market")

# Load on-chain data
onchain_df = storage.load_market_data("BTC", "onchain")
```

### **Expected Data Structure for Training**

The training system expects:
1. **Market Data**: OHLCV + technical indicators
2. **On-Chain Data**: Blockchain metrics
3. **Time-Series Index**: DatetimeIndex for proper time-based splitting
4. **No Sentiment**: Sentiment columns are excluded during training

### **Data Loading Strategy**

The system should handle both structures:
- **Partitioned**: Load from `asset={SYMBOL}/year={YEAR}/month={MONTH}/`
- **Simple**: Load from `{symbol}/` directory and concatenate

---

## 📊 Recommendations

### **1. Standardize Structure**
- Choose one structure (preferably partitioned for scalability)
- Migrate simple structure files to partitioned structure
- Or update `ParquetStorage` to handle both

### **2. Data Validation**
- Verify data completeness across all months
- Check for missing days/months
- Validate schema consistency

### **3. Data Access Pattern**
- Update `ParquetStorage.load_market_data()` to:
  - Check partitioned structure first
  - Fallback to simple structure if needed
  - Support date range queries

### **4. Storage Optimization**
- Consider partitioning by day for market data (like on-chain)
- Implement data retention policies
- Add compression optimization

---

## 🎯 Summary

**Current Structure:**
- ✅ Market data: Dual structure (partitioned + simple hourly)
- ✅ On-chain data: Partitioned by asset/year/month/day
- ⚠️ News data: Directory exists but empty
- ✅ Parquet format: Efficient columnar storage
- ✅ Time-series indexed: Proper datetime indexing

**For GRU Training:**
- System needs to handle both structures
- Data should be loaded and merged properly
- Sentiment columns must be excluded
- Date-based splits require proper time-series indexing

