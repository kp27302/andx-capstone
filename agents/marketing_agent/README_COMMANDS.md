# 🚀 Simple Commands to Start Market Agent

## Quick Start (One Command)

```bash
cd /home/ubuntu/andx-capstone/agents/marketing_agent && ./quick_analysis.sh
```

## Full Dashboard (Python Script)

```bash
cd /home/ubuntu/andx-capstone/agents/marketing_agent && python3 start_agent.py
```

## Manual Commands

### Start Agent
```bash
cd /home/ubuntu/andx-capstone/agents/marketing_agent && python3 market_agent.py
```

### Check Status
```bash
curl -s http://localhost:8000/status | python3 -m json.tool
```

### Analyze Single Coin
```bash
curl -s "http://localhost:8000/analyze/BTC?days=7" | python3 -c "
import json, sys
data = json.load(sys.stdin)
print(f'💰 {data[\"coin\"]}: ${data[\"current_price\"]:,.2f} ({data[\"price_change_24h\"]:+.2f}%)')
print(f'📊 RSI: {data[\"technical_indicators\"][\"rsi_14\"]:.1f}')
print(f'🎯 {data[\"recommendation\"][\"action\"].upper()} ({data[\"recommendation\"][\"confidence\"]}%)')
print(f'📈 Trend: {data[\"trend_analysis\"][\"direction\"]}')
"
```

### Analyze Multiple Coins
```bash
for coin in BTC ETH SOL DOGE ADA; do
  echo "=== $coin ==="
  curl -s "http://localhost:8000/analyze/$coin?days=7" | python3 -c "
import json, sys
data = json.load(sys.stdin)
print(f'💰 ${data[\"current_price\"]:,.2f} ({data[\"price_change_24h\"]:+.2f}%) | RSI: {data[\"technical_indicators\"][\"rsi_14\"]:.1f} | {data[\"recommendation\"][\"action\"].upper()} ({data[\"recommendation\"][\"confidence\"]}%)')
" 2>/dev/null || echo "Error fetching $coin"
done
```

## 🌐 Web Interface

Once started, visit: **http://localhost:8000**

### Available Endpoints:
- `GET /` - Home page
- `GET /status` - System status
- `GET /analyze/{coin}` - Full analysis (BTC, ETH, SOL, DOGE, ADA, etc.)
- `GET /indicators/{coin}` - Technical indicators only
- `GET /strategies/{coin}` - Trading strategies only
- `GET /models/status` - AI model status

## 📊 Current Analysis (Live)

The agent provides real-time analysis including:
- **Price & 24h Change**
- **Technical Indicators** (RSI, MACD, Bollinger Bands, etc.)
- **AI Recommendations** (Buy/Sell/Hold with confidence)
- **Risk Assessment** (Low/Medium/High)
- **Trading Strategies** (Grid, DCA, Mean Reversion)
- **On-chain Analytics** (Whale movements, exchange flows)

## 🔄 Hourly Monitoring

To run analysis every hour:
```bash
cd /home/ubuntu/andx-capstone/agents/marketing_agent && python3 hourly_monitor.py
```

## 🛑 Stop Agent

```bash
pkill -f market_agent.py
```
