# Agentic GRU System - End-to-End Workflow Summary

## 🎯 Quick Overview

The system is a **fully autonomous, self-improving ML pipeline** that trains GRU models for cryptocurrency price prediction using only market and on-chain data (no sentiment in features).

## 📋 Complete Workflow

### **Phase 1: Data Collection** (Automatic)
```
Market Agent → Collects OHLCV + Technical Indicators → Parquet Storage
On-Chain Agent → Collects Blockchain Metrics → Parquet Storage  
News Agent → Collects News (for adaptation only, NOT training)
```

### **Phase 2: Training Pipeline** (Triggered)
```
1. Check Need → Model exists? Accuracy < 90%? → Retrain if needed
2. Feature Selection → Combines market + on-chain → EXCLUDES sentiment → Selects top 25 features
3. Market Analysis → Gets sentiment (adaptation only) → Gets reflection feedback → Assesses volatility
4. Adaptive Training → Adjusts hyperparameters → Generates script → Trains model
5. Validation → Checks accuracy → If < 90%, retrain → If >= 90%, save
6. Save Model → Model checkpoint + Metrics + Scalers
```

### **Phase 3: Continuous Monitoring** (Background)
```
Every Hour:
├── Check accuracy
├── Monitor market conditions  
├── Review reflection feedback
└── Auto-retrain if needed
```

## 🔄 Real-World Example Flow

### Scenario: Training a new BTC model

**Step 1: Trigger Training**
```python
# From main.py or API endpoint
agent = GRUTrainingAgent(enable_adaptive=True)
token = agent.train_model(market_token, onchain_token, "BTC", news_token)
```

**Step 2: System Checks**
```
✅ Model exists? → No → Need to train
✅ Accuracy? → N/A (no model)
✅ Retrain needed? → YES
```

**Step 3: Feature Selection**
```
Input:
├── Market data: OHLCV, volume, indicators (SMA, RSI, MACD, etc.)
├── On-chain: hash rate, active addresses, transaction volume
└── Sentiment: EXCLUDED ❌

Process:
├── Combine market + on-chain
├── Add technical indicators
├── Drop all sentiment columns
└── Select top 25 features using mutual information

Output:
└── 25 features: ['close', 'volume', 'sma_20', 'rsi', 'macd', 
                  'network_hash_rate', 'active_addresses', ...]
```

**Step 4: Market Condition Analysis**
```
Sentiment: "Extreme Greed" (used for hyperparameters only)
Volatility: "high" (> 50 news articles)
Reflection Feedback: "needs_adaptation" = True
```

**Step 5: Adaptive Hyperparameter Selection**
```
Based on conditions:
├── High volatility → hidden_size = 256, dropout = 0.3
├── Adaptation needed → learning_rate = 0.0005, epochs = 150
└── Standard → batch_size = 32, sequence_length = 60
```

**Step 6: Generate & Execute Training Script**
```python
# Generated script: train_gru_BTC_20251122_143000.py

1. Load Data
   ├── market_df = load_market_data("BTC", "market")
   ├── onchain_df = load_market_data("BTC", "onchain")
   └── EXCLUDE sentiment columns

2. Date-Based Splits
   ├── Train: 2025-01-01 to 2025-08-10 (70%)
   ├── Val: 2025-08-11 to 2025-09-20 (15%)
   └── Test: 2025-09-21 to 2025-10-31 (15%)

3. Prepare Sequences
   ├── Create sequences of 60 timesteps
   ├── Scale features (MinMaxScaler)
   └── Create train/val/test datasets

4. Train GRU Model
   ├── Architecture: GRU(256, 2 layers, dropout=0.3)
   ├── Optimizer: Adam(lr=0.0005)
   ├── Training loop: 150 epochs
   ├── Early stopping on validation loss
   └── Save best model

5. Evaluate
   ├── Test accuracy: 92%
   ├── Test loss: 0.0012
   └── Test MAE: 0.008

6. Save Artifacts
   ├── Model: gru_best_model_BTC_25.pth
   ├── Metrics: training_metrics_BTC.json
   └── Scalers: in checkpoint
```

**Step 7: Validation**
```
✅ Accuracy: 92% (>= 90% threshold)
✅ Validation passed
✅ Model saved and ready
```

**Step 8: Continuous Monitoring Starts**
```
Every hour:
├── Check accuracy (still 92%)
├── Check market conditions
├── Review reflection feedback
└── No retraining needed → Continue monitoring
```

### Scenario: Accuracy Drops Below 90%

**Trigger:**
```
Monitor detects: Accuracy = 85% (< 90%)
```

**Response:**
```
1. Auto-retrain triggered
2. Feature selection (may select different features)
3. Market analysis (conditions may have changed)
4. Adaptive training with adjustments
5. Validation: New accuracy = 91%
6. Save new model
7. Continue monitoring
```

## 🎛️ Key Decision Points

### When Does Training Happen?

1. **Initial Training**: No model exists
2. **Accuracy Drop**: Current accuracy < 90%
3. **Market Change**: Significant market condition change
4. **Reflection Feedback**: Reflection agent recommends adaptation
5. **Time-Based**: Minimum 6 hours since last training

### How Are Hyperparameters Adapted?

| Condition | Hidden Size | Dropout | Learning Rate | Epochs |
|-----------|-------------|---------|---------------|--------|
| High Volatility | 256 | 0.3 | 0.001 | 100 |
| Normal | 128 | 0.2 | 0.001 | 100 |
| Adaptation Needed | 128 | 0.2 | 0.0005 | 150 |

### What Features Are Used?

✅ **Included:**
- Market data: OHLCV, volume
- Technical indicators: SMA, RSI, MACD, Bollinger Bands, ATR
- On-chain metrics: hash rate, active addresses, transaction volume

❌ **Excluded:**
- All sentiment columns
- News sentiment
- Market sentiment indicators

## 🔗 Integration Points

### With Main Application (main.py)
```python
# Agents initialized at startup
market_agent = MarketAgent()
onchain_agent = OnChainAgent()
gru_training_agent = GRUTrainingAgent(enable_adaptive=True)

# Training triggered via API or scheduled task
token = gru_training_agent.train_model(
    market_token, onchain_token, "BTC", news_token
)
```

### With Trading Agent
```python
# Trading agent uses GRU predictions
gru_prediction = trading_agent._get_gru_prediction(gru_token, market_token)
```

### With Reflection Agent
```python
# Reflection agent provides feedback
feedback = reflection_agent.evaluate_performance(trades)
# Used for adaptation decisions
```

### With Monitoring System
```python
# Continuous monitoring
monitor = GRUMonitor()
await monitor.start_monitoring(...)
```

## 📊 Data Flow Diagram

```
┌─────────────┐
│ Market Data │──┐
└─────────────┘  │
                 ├──► Feature Selection ──► Training ──► Model
┌──────────────┐ │
│ On-Chain Data│─┘
└──────────────┘

┌─────────────┐
│ News Data   │──► Market Analysis ──► Hyperparameter Adaptation
└─────────────┘    (NOT in features)

┌──────────────────┐
│ Reflection Agent │──► Adaptation Signals ──► Retraining Trigger
└──────────────────┘

┌─────────────┐
│ GRU Monitor │──► Continuous Checks ──► Auto-Retrain
└─────────────┘
```

## 🎯 Key Features

1. **Fully Autonomous**: Runs without human intervention
2. **Self-Improving**: Auto-retrains when accuracy drops
3. **Adaptive**: Adjusts to market conditions
4. **Feature-Optimized**: Automatically selects best features
5. **Sentiment-Free**: Uses only market and on-chain data
6. **Continuous**: Monitors and adapts 24/7

## 🚀 Usage Example

```python
# Initialize with adaptive learning
from app.agents.gru_training_agent import GRUTrainingAgent

agent = GRUTrainingAgent(use_agentic=True, enable_adaptive=True)

# Train model (fully autonomous)
token = agent.train_model(
    market_token=market_token,
    onchain_token=onchain_token,
    symbol="BTC",
    news_token=news_token,
    enable_adaptive_learning=True
)

# System automatically:
# 1. Selects features (excludes sentiment)
# 2. Analyzes market conditions
# 3. Adapts hyperparameters
# 4. Trains model
# 5. Validates (ensures >= 90% accuracy)
# 6. Saves model
# 7. Starts monitoring
```

## 📈 Performance Metrics

- **Accuracy Target**: >= 90%
- **Auto-Retrain**: When accuracy < 90%
- **Monitoring**: Every hour
- **Min Retrain Interval**: 6 hours
- **Feature Count**: 20-30 optimal features
- **Sequence Length**: 60 timesteps

## 🎉 Summary

The system is a **complete, autonomous ML pipeline** that:
- ✅ Collects data automatically
- ✅ Selects optimal features (no sentiment)
- ✅ Trains models with adaptive hyperparameters
- ✅ Validates and ensures >= 90% accuracy
- ✅ Auto-retrains when needed
- ✅ Continuously monitors and adapts
- ✅ Integrates with trading and reflection agents

**The entire system runs end-to-end with minimal human intervention!**

