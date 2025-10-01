# Twitter Integration Setup

## Getting Twitter Bearer Token

To enable Twitter/X tweet scraping, you need to obtain a Twitter Bearer Token:

### Steps:
1. Go to [Twitter Developer Portal](https://developer.twitter.com/)
2. Create a Twitter Developer account (if you don't have one)
3. Create a new App/Project
4. Generate a Bearer Token
5. Copy the Bearer Token

### Configuration:

#### Option 1: Environment Variable
```bash
export TWITTER_BEARER_TOKEN="your_bearer_token_here"
./start.sh
```

#### Option 2: Update start.sh
Edit the `start.sh` file and replace the empty token:
```bash
export TWITTER_BEARER_TOKEN="your_actual_bearer_token_here"
```

#### Option 3: Docker Environment
Add to your docker-compose.yml:
```yaml
environment:
  - TWITTER_BEARER_TOKEN=your_bearer_token_here
```

## What Gets Scraped

The agent will automatically scrape:
- **Crypto-related tweets** using multiple search queries
- **Recent tweets** (last 7 days via Twitter API)
- **Up to 50 tweets** per refresh cycle (configurable)
- **Tweet metadata** including engagement metrics

## Search Queries Used

The agent searches for tweets containing:
1. `bitcoin OR btc OR ethereum OR eth OR crypto OR cryptocurrency`
2. `blockchain OR defi OR nft OR altcoin`
3. `binance OR coinbase OR solana OR cardano`

## API Endpoints

Once configured, you can access Twitter data via:

```bash
# Get all data including tweets
curl "http://localhost:8001/sentiment?limit=10"

# Get only Twitter data
curl "http://localhost:8001/sentiment?source=twitter&limit=10"

# Check if Twitter is configured
curl "http://localhost:8001/sources"
```

## Data Structure

Twitter posts are stored with the same structure as news articles:
- Sentiment analysis (FinBERT)
- Quality classification (reliability, novelty, spam detection)
- Coin type detection
- Engagement metrics from Twitter

## Rate Limits

Twitter API has rate limits:
- **Recent search**: 300 requests per 15-minute window
- **Tweet lookup**: 300 requests per 15-minute window

The agent is designed to respect these limits and will gracefully handle rate limit errors.
