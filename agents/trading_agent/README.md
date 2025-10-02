# 🤖 Advanced Trading Agent

A sophisticated cryptocurrency trading agent that integrates news analysis, market analysis, and AI reasoning to make intelligent trading decisions using DeepSeek LLM.

## 🚀 Features

### Core Capabilities
- **Multi-Source Data Integration**: Combines news sentiment and market technical analysis
- **AI-Powered Decision Making**: Uses DeepSeek-R1-Distill-Llama-8B for reasoning
- **Risk Management**: Advanced risk assessment and position sizing
- **Portfolio Tracking**: Real-time portfolio management and performance metrics
- **Database Storage**: PostgreSQL integration for persistent data storage
- **RESTful API**: FastAPI-based endpoints for integration

### Trading Features
- **Buy/Sell/Hold Decisions**: Intelligent trading recommendations
- **Position Sizing**: Dynamic position sizing based on confidence and risk
- **Portfolio Management**: Automatic portfolio tracking and updates
- **Performance Analytics**: Comprehensive trading performance metrics
- **Risk Controls**: Multiple risk management layers

### Technical Features
- **Real-time Analysis**: Live market and news data integration
- **Caching**: Intelligent data caching for performance
- **Background Processing**: Asynchronous trade execution
- **Error Handling**: Robust error handling and fallbacks
- **Monitoring**: Comprehensive logging and monitoring

## 📋 Prerequisites

### System Requirements
- Python 3.8+
- PostgreSQL 12+
- CUDA-capable GPU (recommended for DeepSeek model)
- 16GB+ RAM (recommended)

### External Services
- **Market Agent**: Running on port 8000
- **News Agent**: Running on port 8001
- **PostgreSQL**: Running on port 5432

## 🛠️ Installation

### 1. Install Dependencies
```bash
cd /home/ubuntu/andx-capstone/agents/trading_agent
pip install -r requirements.txt
```

### 2. Setup PostgreSQL Database
```bash
# Install PostgreSQL (if not already installed)
sudo apt-get update
sudo apt-get install postgresql postgresql-contrib

# Start PostgreSQL service
sudo systemctl start postgresql
sudo systemctl enable postgresql

# Create database
python3 setup_database.py
```

### 3. Configure Environment (Optional)
```bash
# Create .env file
cat > .env << EOF
DB_HOST=localhost
DB_NAME=trading_agent
DB_USER=ubuntu
DB_PASSWORD=your_password
MARKET_AGENT_URL=http://localhost:8000
NEWS_AGENT_URL=http://localhost:8001
DEBUG=false
EOF
```

## 🚀 Quick Start

### 1. Start the Trading Agent
```bash
cd /home/ubuntu/andx-capstone/agents/trading_agent
python3 trading_agent.py
```

### 2. Test the Agent
```bash
python3 test_trading_agent.py
```

### 3. Access API Documentation
Visit: http://localhost:8002/docs

## 📊 API Endpoints

### Core Endpoints
- `GET /` - Service information
- `GET /status` - System status and configuration
- `GET /analyze/{coin}` - Analyze a specific coin for trading
- `POST /execute-trade` - Execute a trade
- `GET /portfolio` - Get current portfolio
- `GET /performance` - Get trading performance metrics

### Analysis Endpoints
- `GET /decisions/{coin}` - Get recent trading decisions for a coin
- `POST /analyze-multiple` - Analyze multiple coins

### Example Usage
```bash
# Analyze BTC
curl "http://localhost:8002/analyze/BTC"

# Get portfolio
curl "http://localhost:8002/portfolio"

# Execute a trade
curl -X POST "http://localhost:8002/execute-trade" \
  -H "Content-Type: application/json" \
  -d '{
    "decision_id": 1,
    "coin": "BTC",
    "action": "buy",
    "amount": 0.001,
    "price": 50000.0
  }'
```

## 🏗️ Architecture

### Components
1. **TradingAgent**: Main orchestrator class
2. **DeepSeekReasoningEngine**: AI reasoning for trading decisions
3. **ExternalDataIntegrator**: Integration with market and news agents
4. **DatabaseManager**: PostgreSQL operations and data persistence
5. **FastAPI Application**: REST API and endpoints

### Data Flow
```
Market Agent ──┐
               ├──→ Trading Agent ──→ DeepSeek ──→ Decision ──→ PostgreSQL
News Agent  ───┘
```

### Database Schema
- **trading_decisions**: Trading decision records
- **portfolio**: Current portfolio positions
- **trading_history**: Trade execution history
- **performance_metrics**: Performance analytics
- **market_data_cache**: Cached market data
- **news_data_cache**: Cached news data

## 🔧 Configuration

### Trading Parameters
```python
TRADING_PARAMS = {
    "min_confidence": 60,        # Minimum confidence for trading
    "max_risk_tolerance": "medium",  # Maximum acceptable risk
    "position_size_multiplier": {
        "high": 0.1,    # 10% for high confidence
        "medium": 0.05, # 5% for medium confidence
        "low": 0.02     # 2% for low confidence
    }
}
```

### Risk Management
```python
RISK_MANAGEMENT = {
    "max_daily_trades": 10,
    "max_portfolio_risk": 0.3,
    "correlation_threshold": 0.7,
    "volatility_threshold": 0.1
}
```

## 📈 Trading Logic

### Decision Process
1. **Data Collection**: Fetch market and news data
2. **AI Analysis**: DeepSeek processes data for trading insights
3. **Risk Assessment**: Evaluate risk factors and position sizing
4. **Decision Generation**: Generate buy/sell/hold recommendation
5. **Storage**: Save decision to database
6. **Execution**: Execute trades based on decisions

### Risk Management
- **Position Sizing**: Based on confidence and risk level
- **Stop Loss**: Automatic stop-loss implementation
- **Take Profit**: Profit-taking strategies
- **Correlation Analysis**: Avoid over-concentration
- **Volatility Control**: Manage high-volatility positions

## 🔍 Monitoring

### Performance Metrics
- **Win Rate**: Percentage of profitable trades
- **Sharpe Ratio**: Risk-adjusted returns
- **Maximum Drawdown**: Largest peak-to-trough decline
- **Total Return**: Overall portfolio performance
- **Trade Execution Rate**: Percentage of decisions executed

### Logging
- **Decision Logs**: All trading decisions with reasoning
- **Execution Logs**: Trade execution records
- **Error Logs**: System errors and exceptions
- **Performance Logs**: Performance metrics over time

## 🧪 Testing

### Run Tests
```bash
# Comprehensive test suite
python3 test_trading_agent.py

# Individual component tests
python3 -m pytest tests/
```

### Test Coverage
- Service availability
- Trading analysis
- Portfolio operations
- Performance metrics
- Multiple coin analysis
- Recent decisions

## 🔒 Security

### Data Protection
- **Encrypted Connections**: HTTPS for external communications
- **Database Security**: Secure PostgreSQL configuration
- **API Authentication**: Token-based authentication (configurable)
- **Input Validation**: Comprehensive input sanitization

### Risk Controls
- **Position Limits**: Maximum position sizes
- **Daily Limits**: Maximum daily trade counts
- **Risk Thresholds**: Automatic risk-based position reduction
- **Emergency Stops**: Manual and automatic trading halts

## 📚 Examples

### Basic Analysis
```python
import requests

# Analyze BTC
response = requests.get("http://localhost:8002/analyze/BTC")
decision = response.json()

print(f"Decision: {decision['decision']}")
print(f"Confidence: {decision['confidence']}%")
print(f"Reasoning: {decision['reasoning']}")
```

### Portfolio Management
```python
# Get portfolio
response = requests.get("http://localhost:8002/portfolio")
portfolio = response.json()

print(f"Total Value: ${portfolio['total_value']:,.2f}")
print(f"Total Return: {portfolio['total_return']:.2f}%")
```

### Trade Execution
```python
# Execute trade
trade_data = {
    "decision_id": 1,
    "coin": "BTC",
    "action": "buy",
    "amount": 0.001,
    "price": 50000.0
}

response = requests.post(
    "http://localhost:8002/execute-trade",
    json=trade_data
)
```

## 🚨 Troubleshooting

### Common Issues
1. **Database Connection**: Check PostgreSQL service and credentials
2. **Model Loading**: Ensure sufficient GPU memory for DeepSeek
3. **External Services**: Verify market and news agents are running
4. **Memory Issues**: Reduce batch sizes or use CPU fallback

### Debug Mode
```bash
export DEBUG=true
python3 trading_agent.py
```

### Logs
```bash
# View application logs
tail -f logs/trading_agent.log

# View database logs
sudo tail -f /var/log/postgresql/postgresql-*.log
```

## 🤝 Integration

### With Market Agent
- Real-time technical analysis
- Risk assessment data
- Price and volume information

### With News Agent
- Sentiment analysis
- News impact scoring
- Market-moving events

### With Other Systems
- Webhook notifications
- Database exports
- API integrations

## 📝 License

This project is part of the ANDX Capstone project.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section
2. Review logs for error messages
3. Test individual components
4. Verify external service availability

---

**Note**: This is a sophisticated trading system. Always test thoroughly and understand the risks before using with real funds.
