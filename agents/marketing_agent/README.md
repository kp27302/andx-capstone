# Enhanced Crypto Market Analysis Agent

A sophisticated cryptocurrency market analysis system that combines multiple AI models (FinGPT, DeepSeek, Qwen) with advanced technical indicators, on-chain analytics, and evaluation strategies to provide comprehensive trading recommendations.

## 🚀 Features

### Multi-Model AI Analysis
- **FinGPT**: Specialized financial analysis with LoRA fine-tuning
- **DeepSeek**: Advanced reasoning and logical analysis
- **Qwen**: General-purpose market context analysis
- **Ensemble Decision Making**: Weighted voting system combining all models

### Technical Indicators
- **Moving Averages**: SMA, EMA (20, 50, 200 periods)
- **Momentum**: RSI, Stochastic, Williams %R
- **Trend**: MACD, ADX, ATR
- **Volatility**: Bollinger Bands
- **Volume**: Volume analysis and patterns

### On-Chain Analytics (Simulated)
- **Whale Movements**: Large transaction analysis
- **Exchange Flows**: Inflow/outflow patterns
- **Network Health**: Transaction count, active addresses

### Evaluation Strategies
- **Grid Trading**: Automated grid strategy analysis
- **Dollar Cost Averaging (DCA)**: Systematic investment analysis
- **Mean Reversion**: Statistical mean reversion signals

### Supported Cryptocurrencies
BTC, ETH, SOL, ADA, DOT, MATIC, AVAX, LINK, UNI, ATOM

## 📊 API Endpoints

### Core Analysis
- `GET /analyze/{coin_code}` - Complete analysis for a single coin
- `GET /analyze/multiple?coins=BTC,ETH,SOL` - Multi-coin analysis
- `GET /market/overview` - Market overview for all supported coins

### Specialized Endpoints
- `GET /indicators/{coin_code}` - Technical indicators only
- `GET /strategies/{coin_code}` - Evaluation strategies only
- `GET /ai-analysis/{coin_code}` - AI analysis from all models
- `GET /ensemble/{coin_code}` - Detailed ensemble analysis

### System Status
- `GET /status` - System health and model status
- `GET /models/status` - Individual model status and weights

## 🔧 Installation & Setup

### Prerequisites
```bash
pip install torch transformers peft fastapi uvicorn pandas numpy requests
```

### Model Setup
Ensure the following models are available:
- `/home/ubuntu/andx-capstone/models/Llama-2-7b-chat-hf`
- `/home/ubuntu/andx-capstone/models/fingpt-forecaster_dow30_llama2-7b_lora`
- `/home/ubuntu/andx-capstone/models/DeepSeek-R1-Distill-Llama-8B`
- `/home/ubuntu/andx-capstone/models/qwen2.5-32b-instruct`

### Environment Variables
```bash
export LIVECOINWATCH_API_KEY="your_api_key_here"
```

## 🚀 Usage

### Start the Server
```bash
python market_agent.py
```

### Test the Agent
```bash
python test_market_agent.py
```

### Example API Calls

#### Single Coin Analysis
```bash
curl "http://localhost:8000/analyze/BTC?days=30"
```

#### Multi-Coin Analysis
```bash
curl "http://localhost:8000/analyze/multiple?coins=BTC,ETH,SOL&days=30"
```

#### AI Analysis Only
```bash
curl "http://localhost:8000/ai-analysis/BTC?days=30"
```

#### Ensemble Analysis
```bash
curl "http://localhost:8000/ensemble/BTC?days=30"
```

## 📈 Output Format

### Complete Analysis Response
```json
{
  "coin": "BTC",
  "timestamp": "2025-01-01T12:00:00Z",
  "current_price": 45000.00,
  "market_cap": 850000000000,
  "volume_24h": 25000000000,
  "price_change_24h": 2.5,
  "technical_indicators": {
    "rsi_14": 65.5,
    "sma_20": 44500.00,
    "sma_50": 43000.00,
    "macd_line": 150.25,
    "bollinger_upper": 46000.00,
    "bollinger_lower": 44000.00
  },
  "onchain_analytics": {
    "whale_movements": {
      "whale_activity": "high",
      "large_transactions": 15,
      "volume_spike": true
    },
    "exchange_flows": {
      "net_flow": "inflow",
      "flow_strength": "strong"
    }
  },
  "evaluation_strategies": {
    "grid": {
      "strategy": "grid",
      "success_rate": 0.75,
      "recommended": true
    },
    "dca": {
      "strategy": "dca",
      "roi_percent": 12.5,
      "recommended": true
    },
    "mean_reversion": {
      "strategy": "mean_reversion",
      "z_score": -1.8,
      "oversold": true,
      "recommended": true
    }
  },
  "ai_analysis": {
    "individual_models": {
      "fingpt": {
        "technical_sentiment": "bullish",
        "trading_recommendation": "buy",
        "confidence": 85
      },
      "deepseek": {
        "market_logic": "bullish",
        "recommendation": "buy",
        "confidence": 78
      },
      "qwen": {
        "overall_sentiment": "bullish",
        "recommendation": "buy",
        "confidence": 82
      }
    },
    "ensemble_analysis": {
      "sentiment": "bullish",
      "action": "buy",
      "confidence": 81.67,
      "model_agreement": {
        "sentiment_distribution": {"bullish": 0.8, "bearish": 0.0, "neutral": 0.2},
        "action_distribution": {"buy": 0.8, "sell": 0.0, "hold": 0.2}
      }
    }
  },
  "recommendation": {
    "action": "buy",
    "confidence": 85.0,
    "sentiment": "bullish",
    "position_size": "medium",
    "timeframe": "medium",
    "model_agreement": 80.0,
    "strategy_support": 3,
    "reasoning": [
      "FINGPT: Strong technical patterns indicate bullish momentum",
      "DEEPSEEK: Statistical analysis shows high probability of upward movement",
      "QWEN: Market context supports positive outlook",
      "DCA strategy supports buying",
      "Mean reversion: oversold condition"
    ]
  }
}
```

## 🧠 Model Configuration

### Model Weights
- **FinGPT**: 40% (Financial specialization)
- **DeepSeek**: 35% (Reasoning and logic)
- **Qwen**: 25% (General market context)

### Customization
Modify `MODEL_CONFIGS` in `market_agent.py` to adjust:
- Model weights
- Model paths
- Analysis focus areas

## 🔍 Technical Details

### Memory Management
- Automatic 8-bit quantization for GPU memory efficiency
- CPU fallback for large models
- Memory cleanup between analyses

### Error Handling
- Graceful model loading failures
- Fallback to available models
- Comprehensive error reporting

### Performance
- Parallel model loading
- Efficient data processing
- Cached technical indicators

## 🤝 Integration with Trading Agents

The market agent provides structured JSON output that can be consumed by trading agents:

```python
# Example integration
import requests

def get_trading_signal(coin):
    response = requests.get(f"http://localhost:8000/analyze/{coin}")
    data = response.json()
    
    recommendation = data['recommendation']
    if recommendation['action'] == 'buy' and recommendation['confidence'] > 70:
        return {
            'action': 'buy',
            'amount': recommendation['position_size'],
            'confidence': recommendation['confidence'],
            'reasoning': recommendation['reasoning']
        }
    return {'action': 'hold'}
```

## 📝 Logging

All analyses are logged to `agent_log.jsonl` for:
- Performance monitoring
- Model accuracy tracking
- Strategy effectiveness analysis

## 🚨 Risk Disclaimer

This system is for educational and research purposes. Cryptocurrency trading involves significant risk. Always:
- Do your own research
- Never invest more than you can afford to lose
- Consider professional financial advice
- Test strategies with small amounts first

## 📞 Support

For issues or questions:
1. Check the logs in `agent_log.jsonl`
2. Verify model paths and API keys
3. Test with the provided test script
4. Review the API documentation

## 🔄 Updates

### Version 2.0.0
- Multi-model ensemble analysis
- Enhanced technical indicators
- Improved on-chain analytics simulation
- Advanced evaluation strategies
- Comprehensive API endpoints
- Better error handling and logging
