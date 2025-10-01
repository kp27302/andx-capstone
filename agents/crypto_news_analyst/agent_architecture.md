# 🏗️ Crypto Sentiment Analysis Agent Architecture

## 📊 System Overview

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           CRYPTO SENTIMENT ANALYSIS AGENT                        │
│                              (FastAPI + Async)                                  │
└─────────────────────────────────────────────────────────────────────────────────┘
```

## 🔄 Data Flow Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   DATA SOURCES  │    │   SCRAPERS      │    │   PROCESSORS    │    │   STORAGE       │
│                 │    │                 │    │                 │    │                 │
│ ┌─────────────┐ │    │ ┌─────────────┐ │    │ ┌─────────────┐ │    │ ┌─────────────┐ │
│ │ News Sites  │ │───▶│ │ News        │ │───▶│ │ Sentiment   │ │───▶│ │ PostgreSQL  │ │
│ │ • CoinDesk  │ │    │ │ Scraper     │ │    │ │ Analyzer    │ │    │ │ Database    │ │
│ │ • Cointeleg │ │    │ │             │ │    │ │ • FinBERT   │ │    │ │             │ │
│ │ • Decrypt   │ │    │ │             │ │    │ │ • DeepSeek  │ │    │ │             │ │
│ │ • TheBlock  │ │    │ │             │ │    │ │             │ │    │ │             │ │
│ └─────────────┘ │    │ └─────────────┘ │    │ └─────────────┘ │    │ └─────────────┘ │
│                 │    │                 │    │                 │    │                 │
│ ┌─────────────┐ │    │ ┌─────────────┐ │    │ ┌─────────────┐ │    │ ┌─────────────┐ │
│ │ Social Media│ │───▶│ │ Social      │ │───▶│ │ Quality     │ │───▶│ │ Redis       │ │
│ │ • Twitter/X │ │    │ │ Scraper     │ │    │ │ Classifier  │ │    │ │ Cache       │ │
│ │ • Reddit    │ │    │ │ • Tweepy    │ │    │ │ • Reliability│ │    │ │             │ │
│ │             │ │    │ │ • PRAW      │ │    │ │ • Novelty   │ │    │ │             │ │
│ └─────────────┘ │    │ └─────────────┘ │    │ │ • Spam      │ │    │ └─────────────┘ │
└─────────────────┘    └─────────────────┘    │ └─────────────┘ │    └─────────────────┘
                                              │                 │
                                              │ ┌─────────────┐ │
                                              │ │ Data        │ │
                                              │ │ Processor   │ │
                                              │ └─────────────┘ │
                                              └─────────────────┘
```

## ⚙️ Core Components

### 1. **API Layer (FastAPI)**
```
┌─────────────────────────────────────────────────────────────────┐
│                        API ENDPOINTS                            │
├─────────────────────────────────────────────────────────────────┤
│ • /health          - Health check                              │
│ • /status          - System status & metrics                   │
│ • /sentiment       - Query sentiment data                      │
│ • /sources         - Data source information                   │
│ • /docs            - API documentation                         │
└─────────────────────────────────────────────────────────────────┘
```

### 2. **Scheduler Service**
```
┌─────────────────────────────────────────────────────────────────┐
│                    SCHEDULER (APScheduler)                     │
├─────────────────────────────────────────────────────────────────┤
│ • Interval: 30 minutes                                         │
│ • Job: crypto_sentiment_job                                    │
│ • Status: Running/Stopped                                      │
│ • Next Run: Calculated automatically                           │
└─────────────────────────────────────────────────────────────────┘
```

### 3. **Data Scrapers**
```
┌─────────────────────────────────────────────────────────────────┐
│                        SCRAPERS                                │
├─────────────────────────────────────────────────────────────────┤
│ News Scraper:                                                   │
│ • RSS Feed Parser (feedparser)                                 │
│ • Sources: CoinDesk, Cointelegraph, Decrypt, TheBlock          │
│ • Rate: 20-50 articles per source                              │
│                                                                 │
│ Social Scraper:                                                 │
│ • Twitter API v2 (tweepy)                                      │
│ • Reddit API (PRAW) - Not implemented                          │
│ • Rate: 50 tweets, 20 Reddit posts                             │
└─────────────────────────────────────────────────────────────────┘
```

### 4. **Sentiment Analysis Engine**
```
┌─────────────────────────────────────────────────────────────────┐
│                    SENTIMENT ANALYZER                          │
├─────────────────────────────────────────────────────────────────┤
│ Primary Model: FinBERT                                         │
│ • Financial sentiment analysis                                  │
│ • CPU-based inference                                          │
│ • High accuracy for financial text                             │
│                                                                 │
│ Fallback Model: DeepSeek R1                                    │
│ • Currently disabled (path format issues)                      │
│ • Would be used if FinBERT fails                               │
└─────────────────────────────────────────────────────────────────┘
```

### 5. **Quality Classification**
```
┌─────────────────────────────────────────────────────────────────┐
│                   QUALITY CLASSIFIER                           │
├─────────────────────────────────────────────────────────────────┤
│ • Reliability Score: Source credibility                        │
│ • Novelty Score: Content freshness                             │
│ • Spam Score: Spam detection                                   │
│ • Coin Type Detection: Crypto asset identification             │
└─────────────────────────────────────────────────────────────────┘
```

## 🗄️ Data Storage

### PostgreSQL Database Schema
```
┌─────────────────────────────────────────────────────────────────┐
│                        DATABASE TABLES                         │
├─────────────────────────────────────────────────────────────────┤
│ news_articles:                                                  │
│ • id, title, content, url, source                              │
│ • sentiment, confidence_score, model_used                      │
│ • coin_type, reliability_score, novelty_score                  │
│ • spam_score, is_spam, published_at, scraped_at                │
│                                                                 │
│ social_posts:                                                   │
│ • id, post_id (BIGINT), content, author, platform              │
│ • sentiment, confidence_score, model_used                      │
│ • coin_type, reliability_score, novelty_score                  │
│ • spam_score, is_spam, posted_at, scraped_at                   │
│                                                                 │
│ sentiment_cache:                                                │
│ • id, cache_key, coin_type, sentiment_data                     │
│ • created_at, expires_at                                        │
│                                                                 │
│ analysis_logs:                                                  │
│ • id, analysis_type, input_data, results                       │
│ • timestamp, processing_time                                    │
└─────────────────────────────────────────────────────────────────┘
```

### Redis Cache
```
┌─────────────────────────────────────────────────────────────────┐
│                        REDIS CACHE                             │
├─────────────────────────────────────────────────────────────────┤
│ • news:{source}:{limit} - Cached news articles                 │
│ • sentiment:{coin}:{time_range} - Cached sentiment data        │
│ • social:{platform}:{limit} - Cached social posts              │
│ • TTL: 30 minutes (1800 seconds)                               │
└─────────────────────────────────────────────────────────────────┘
```

## 🔄 Processing Pipeline

```
1. SCHEDULER TRIGGER (Every 30 minutes)
   ↓
2. DATA SCRAPING
   ├── News Articles (RSS feeds)
   └── Social Posts (Twitter API)
   ↓
3. SENTIMENT ANALYSIS
   ├── FinBERT (Primary)
   └── DeepSeek (Fallback - disabled)
   ↓
4. QUALITY CLASSIFICATION
   ├── Reliability scoring
   ├── Novelty detection
   └── Spam detection
   ↓
5. DATA STORAGE
   ├── PostgreSQL (Persistent)
   └── Redis (Cache)
   ↓
6. API RESPONSE
   └── JSON formatted results
```

## 🚨 Current Issues & Status

### ✅ Working Components
- FastAPI server
- News scraping (CoinDesk, Cointelegraph, Decrypt)
- FinBERT sentiment analysis
- PostgreSQL storage
- Redis cache (fixed)
- 30-minute scheduler

### ⚠️ Known Issues
- DeepSeek model disabled (path format)
- Twitter API rate limits (429 errors)
- Reddit scraper not implemented
- Some cache permission errors (being resolved)

### 📊 Performance Metrics
- **Processing Rate**: 17 items per cycle
- **Error Rate**: 45 errors (mostly Twitter rate limits)
- **Success Rate**: ~70% (news articles)
- **Cache Hit Rate**: Variable (Redis working)

## 🔧 Configuration

### Environment Variables
```bash
FINBERT_MODEL_PATH="/home/ubuntu/andx-capstone/models/finbert"
DEEPSEEK_MODEL_PATH="/home/ubuntu/andx-capstone/models/DeepSeek-R1-Distill-Llama-8B"
DATABASE_URL="postgresql+psycopg://kartik:test@127.0.0.1:5433/andx"
REDIS_URL="redis://:test@127.0.0.1:6379/0"
TWITTER_BEARER_TOKEN="[configured]"
API_PORT="8001"
SCRAPING_INTERVAL_MINUTES="30"
```

## 🚀 Deployment

### Local Development
```bash
./start.sh
# or
python main.py
```

### Docker (Available)
```bash
docker-compose up -d
```

## 📈 Monitoring

### Health Checks
- `/health` - Basic health status
- `/status` - Detailed system metrics
- `/sources` - Data source status

### Logs
- Application logs: `logs/crypto_sentiment.log`
- Error tracking: Built-in error handling
- Performance metrics: Processing times, success rates
