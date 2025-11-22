# Live Data & Redis Storage Setup

## ✅ Implementation Complete

The system now fetches **LIVE prices** and stores them in **Redis** for fast retrieval.

## 🔄 Live Price Fetching

### Features:
1. **Real-time Price Updates**: Fetches live prices from LiveCoinWatch API
2. **Redis Storage**: Prices stored in Redis with 60-second TTL for fast retrieval
3. **Background Service**: Continuous price updates every 60 seconds for BTC and ETH
4. **Price History**: Last 24 hours of prices stored in Redis
5. **Fast Retrieval**: All endpoints use cached prices from Redis

## 📊 Data Storage

### Redis Keys:
- `live_price:{symbol}` - Current live price (TTL: 60s)
- `price_history:{symbol}` - 24h price history (TTL: 24h)
- `sentiment:{symbol}` - Market sentiment (TTL: 3min)
- `confidence:{symbol}` - Recommendation confidence (TTL: 5min)

### Parquet Storage:
- Historical data still stored in Parquet format
- Location: `data/raw/market/{symbol}/`

## 🚀 Endpoints Updated

### `/api/market_status`
- **Now uses**: Live prices from Redis
- **Updates**: Every 60 seconds automatically
- **Returns**: Live prices, 24h change, volume, sentiment

### `/api/price_chart`
- **Now uses**: Live price history from Redis (last 24h)
- **Real-time**: Chart data from continuously updated prices

### `/api/recommendation`
- **Now uses**: Live current price for recommendations
- **Stores**: Confidence score in Redis for fast retrieval

## ⚙️ Configuration

### Redis Setup:
```bash
# Install Redis (if not installed)
sudo apt-get install redis-server

# Start Redis
sudo systemctl start redis-server

# Check status
redis-cli ping  # Should return "PONG"
```

### Environment Variables:
```bash
# Required
LIVECOINWATCH_API_KEY=your_api_key_here

# Redis (optional, defaults to localhost:6379)
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0
```

## 🔧 Background Service

The server automatically starts a background task on startup that:
- Fetches live prices for BTC and ETH every 60 seconds
- Stores prices in Redis
- Maintains 24-hour price history
- Updates continuously while server is running

## 📈 Performance Benefits

1. **Fast Retrieval**: Prices from Redis (sub-millisecond)
2. **Reduced API Calls**: Cached prices prevent excessive API usage
3. **Real-time Data**: Always up-to-date within 60 seconds
4. **Scalable**: Redis handles multiple concurrent requests
5. **Reliable**: Falls back to cached data if API fails

## 🧪 Testing

```bash
# Test live price fetching
curl http://localhost:8000/api/market_status

# Check Redis
redis-cli
> GET live_price:BTC
> GET live_price:ETH
> KEYS live_price:*
```

## 📝 Notes

- Prices update every 60 seconds automatically
- Redis cache prevents API rate limits
- Historical data still saved to Parquet for long-term storage
- All endpoints now use live data from Redis
- System gracefully falls back if Redis unavailable

