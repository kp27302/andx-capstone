# End-to-End Agentic GRU System Flow

## 🎯 System Overview

The Agentic GRU System is a fully autonomous machine learning pipeline that:
1. Collects market and on-chain data
2. Selects optimal features (excluding sentiment)
3. Trains GRU models with adaptive hyperparameters
4. Validates model performance
5. Auto-retrains when accuracy drops below 90%
6. Continuously monitors and adapts to market conditions

## 📊 Complete End-to-End Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                   1. DATA COLLECTION PHASE                       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
        ┌─────────────────────────────────────┐
        │   Market Agent                     │
        │   - Collects OHLCV data            │
        │   - Calculates technical indicators│
        │   - Stores in Parquet format       │
        └─────────────────────────────────────┘
                      │
                      ▼
        ┌─────────────────────────────────────┐
        │   On-Chain Agent                   │
        │   - Collects blockchain metrics    │
        │   - Network statistics             │
        │   - Transaction data               │
        └─────────────────────────────────────┘
                      │
                      ▼
        ┌─────────────────────────────────────┐
        │   News Agent (for adaptation only) │
        │   - Collects news articles         │
        │   - Analyzes sentiment             │
        │   - Used for hyperparameter tuning │
        │   - NOT used in training features  │
        └─────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│             2. AGENTIC GRU TRAINING PIPELINE                    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
        ┌─────────────────────────────────────┐
        │   Step 1: Check Retraining Need    │
        │   - Model exists?                   │
        │   - Accuracy >= 90%?                 │
        │   - Min interval (6h) passed?       │
        └─────────────────────────────────────┘
                      │
                      ▼
        ┌─────────────────────────────────────┐
        │   Step 2: Feature Selection Agent  │
        │   - Combines market + on-chain data│
        │   - EXCLUDES sentiment columns      │
        │   - Statistical feature selection   │
        │   - Selects top 20-30 features      │
        └─────────────────────────────────────┘
                      │
                      ▼
        ┌─────────────────────────────────────┐
        │   Step 3: Market Condition Analysis│
        │   - Gets market sentiment           │
        │   - Gets reflection agent feedback  │
        │   - Assesses volatility            │
        │   - Determines adaptation needs    │
        └─────────────────────────────────────┘
                      │
                      ▼
        ┌─────────────────────────────────────┐
        │   Step 4: Adaptive Training         │
        │   - Adjusts hyperparameters:        │
        │     • High volatility → 256 units  │
        │     • Normal → 128 units            │
        │     • Adaptation needed → LR 0.0005  │
        │   - Generates training script       │
        │   - Executes training               │
        └─────────────────────────────────────┘
                      │
                      ▼
        ┌─────────────────────────────────────┐
        │   Step 5: Model Validation          │
        │   - Evaluates test accuracy         │
        │   - Checks if >= 90%                │
        │   - Provides recommendations       │
        └─────────────────────────────────────┘
                      │
                      ▼
        ┌─────────────────────────────────────┐
        │   Step 6: Auto-Retraining Check    │
        │   - If accuracy < 90%:              │
        │     → Retrain with adjustments      │
        │   - If >= 90%:                      │
        │     → Save model & metrics          │
        └─────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│             3. CONTINUOUS MONITORING & ADAPTATION               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
        ┌─────────────────────────────────────┐
        │   GRU Monitor Service                │
        │   - Checks accuracy every hour        │
        │   - Monitors market conditions        │
        │   - Reviews reflection feedback       │
        │   - Triggers retraining if needed     │
        └─────────────────────────────────────┘
                              │
                              ▼
        ┌─────────────────────────────────────┐
        │   Reflection Agent Integration      │
        │   - Evaluates trading performance   │
        │   - Identifies when traders fail     │
        │   - Provides adaptation signals     │
        └─────────────────────────────────────┘
```

## 🔄 Detailed Step-by-Step Process

### Phase 1: Data Collection

#### 1.1 Market Data Collection
```python
MarketAgent.collect_data(symbol="BTC")
├── Fetches OHLCV data from APIs
├── Calculates technical indicators:
│   ├── SMA (Simple Moving Average)
│   ├── RSI (Relative Strength Index)
│   ├── MACD (Moving Average Convergence Divergence)
│   ├── Bollinger Bands
│   ├── ATR (Average True Range)
│   └── Volume SMA
├── Stores in Parquet format: data/raw/market/BTC/
└── Returns MarketAgentToken
```

#### 1.2 On-Chain Data Collection
```python
OnChainAgent.collect_data(symbol="BTC")
├── Fetches blockchain metrics:
│   ├── Network hash rate
│   ├── Active addresses
│   ├── Transaction volumes
│   ├── Mining difficulty
│   └── Other on-chain metrics
├── Stores in Parquet format: data/raw/onchain/BTC/
└── Returns OnChainAgentToken
```

#### 1.3 News Data Collection (for adaptation only)
```python
NewsAgent.collect_data(symbol="BTC")
├── Scrapes news from multiple sources
├── Analyzes sentiment using FinBERT
├── Aggregates sentiment scores
├── Used ONLY for hyperparameter adaptation
└── NOT included in training features
```

### Phase 2: Agentic GRU Training Pipeline

#### 2.1 Entry Point
```python
# From main.py or trading system
from app.agents.gru_training_agent import GRUTrainingAgent

agent = GRUTrainingAgent(use_agentic=True, enable_adaptive=True)
token = agent.train_model(
    market_token=market_token,
    onchain_token=onchain_token,
    symbol="BTC",
    news_token=news_token,
    enable_adaptive_learning=True
)
```

#### 2.2 Check Retraining Need
```python
def _should_retrain(symbol, force_retrain):
    ├── Check if model exists
    ├── If not → return True (need to train)
    ├── Check last retrain time
    │   └── If < 6 hours ago → return False
    ├── Check current accuracy
    │   └── If < 90% → return True
    └── Return decision
```

#### 2.3 Feature Selection (Agentic)
```python
def _select_features(market_token, onchain_token, symbol):
    ├── Combine market + on-chain data
    ├── Add technical indicators
    ├── EXCLUDE sentiment columns
    │   └── Drop all columns with "sentiment" in name
    ├── Feature Selection Agent:
    │   ├── Analyzes available features
    │   ├── Uses statistical methods:
    │   │   ├── Mutual Information
    │   │   ├── Correlation
    │   │   └── F-Regression
    │   └── Selects top 20-30 features
    ├── Final filter: Remove any sentiment features
    └── Return selected features list
```

**Example Selected Features:**
- `close`, `volume`, `high`, `low`
- `sma_20`, `sma_50`, `rsi`, `macd`
- `network_hash_rate`, `active_addresses`
- `transaction_volume`, `mining_difficulty`

#### 2.4 Market Condition Analysis
```python
def _analyze_market_conditions(symbol, news_token):
    ├── Get market sentiment (for adaptation only)
    ├── Get reflection agent feedback:
    │   ├── Win rate
    │   ├── Trading performance
    │   └── Adaptation recommendations
    ├── Assess market volatility:
    │   └── High if > 50 news articles
    └── Return market conditions dict:
        ├── sentiment: "Neutral" | "Extreme Fear" | "Extreme Greed"
        ├── market_volatility: "high" | "normal"
        └── adaptation_needed: True | False
```

#### 2.5 Adaptive Training
```python
def _train_model_agentic(...):
    ├── Prepare data (EXCLUDE sentiment)
    ├── Adjust hyperparameters based on conditions:
    │   ├── High volatility:
    │   │   ├── hidden_size = 256
    │   │   └── dropout = 0.3
    │   ├── Normal:
    │   │   ├── hidden_size = 128
    │   │   └── dropout = 0.2
    │   └── Adaptation needed:
    │       ├── learning_rate = 0.0005
    │       └── epochs = 150
    ├── Generate training script:
    │   ├── Loads market + on-chain data
    │   ├── EXCLUDES sentiment
    │   ├── Date-based splits (70/15/15)
    │   ├── GRU model architecture
    │   ├── Training loop with validation
    │   └── Saves model + metrics
    ├── Execute training script
    └── Load trained model
```

**Training Script Structure:**
```python
# Generated script: train_gru_BTC_20251122_143000.py
1. Load data from Parquet
   ├── market_df = load_market_data("BTC", "market")
   ├── onchain_df = load_market_data("BTC", "onchain")
   └── EXCLUDE sentiment columns

2. Date-based splits
   ├── Training: 2025-01-01 to 2025-08-10 (70%)
   ├── Validation: 2025-08-11 to 2025-09-20 (15%)
   └── Test: 2025-09-21 to 2025-10-31 (15%)

3. Prepare sequences
   ├── Sequence length: 60 timesteps
   ├── Scale features (MinMaxScaler)
   └── Create sequences for GRU

4. Train GRU model
   ├── Architecture: GRU(128/256, 2 layers, dropout)
   ├── Optimizer: Adam
   ├── Learning rate scheduler
   ├── Early stopping on validation loss
   └── Save best model

5. Evaluate on test set
   ├── Calculate test loss (MSE)
   ├── Calculate test MAE
   └── Calculate test accuracy (% within 2%)

6. Save artifacts
   ├── Model: gru_best_model_BTC_25.pth
   ├── Metrics: training_metrics_BTC.json
   └── Scalers: included in model checkpoint
```

#### 2.6 Model Validation
```python
def _validate_model(symbol, training_result):
    ├── Validation Agent:
    │   ├── Checks model accuracy
    │   ├── Verifies model file exists
    │   ├── Assesses if >= 90% threshold
    │   └── Provides recommendations
    ├── Load metrics from JSON file
    └── Return validation results:
        ├── accuracy: float
        ├── test_loss: float
        ├── test_mae: float
        └── validation_passed: bool
```

#### 2.7 Auto-Retraining (if needed)
```python
if accuracy < 90%:
    ├── Print warning
    ├── Retrain with adjustments:
    │   ├── Try different features
    │   ├── Adjust hyperparameters
    │   └── More epochs if needed
    └── Repeat until accuracy >= 90%
```

### Phase 3: Continuous Monitoring

#### 3.1 GRU Monitor Service
```python
monitor = GRUMonitor()
await monitor.start_monitoring(
    symbol="BTC",
    get_market_token_fn=lambda s: market_token,
    get_onchain_token_fn=lambda s: onchain_token,
    get_news_token_fn=lambda s: news_token
)
```

**Monitoring Loop:**
```python
Every hour:
├── Get latest market token
├── Get latest on-chain token
├── Get latest news token
├── Check accuracy:
│   ├── Load model metrics
│   ├── Check if < 90%
│   └── Check market conditions
├── If retraining needed:
│   └── Trigger adaptive training
└── Continue monitoring
```

#### 3.2 Reflection Agent Integration
```python
ReflectionAgent.evaluate_performance(trades)
├── Evaluates trading performance
├── Calculates win rate
├── Identifies errors and opportunities
├── Generates improvement rules
└── Returns feedback:
    ├── needs_adaptation: bool
    ├── recommendations: list
    └── expected_improvement: float
```

## 📁 Data Flow

```
Raw Data Sources
    │
    ├── Market Data → Parquet → MarketAgentToken
    │   └── data/raw/market/BTC/
    │
    ├── On-Chain Data → Parquet → OnChainAgentToken
    │   └── data/raw/onchain/BTC/
    │
    └── News Data → NewsAgentToken (adaptation only)
        └── NOT used in training features

Feature Selection
    │
    ├── Combine market + on-chain
    ├── Add indicators
    ├── EXCLUDE sentiment
    └── Select top 20-30 features

Training
    │
    ├── Date-based splits
    ├── Sequence creation (60 timesteps)
    ├── Scaling
    └── GRU training

Model Artifacts
    │
    ├── Model: data/models/gru/gru_best_model_BTC_25.pth
    ├── Metrics: data/models/gru/training_metrics_BTC.json
    └── Script: data/models/gru/train_gru_BTC_*.py

Inference
    │
    ├── Load model checkpoint
    ├── Prepare input sequence (last 60 timesteps)
    ├── Scale features
    └── Predict price
```

## 🔧 Key Components

### 1. AgenticGRUSystem
- Main orchestrator
- Coordinates all agents
- Manages training pipeline
- Handles adaptive learning

### 2. Feature Selection Agent
- Selects optimal features
- Uses statistical methods
- Excludes sentiment

### 3. Training Agent
- Writes training scripts
- Executes training
- Saves artifacts

### 4. Validation Agent
- Validates performance
- Checks accuracy threshold
- Provides recommendations

### 5. Adaptive Learning Agent
- Monitors accuracy
- Triggers retraining
- Adapts to market conditions

### 6. GRUMonitor
- Continuous monitoring
- Periodic accuracy checks
- Auto-retraining triggers

## 🎯 Decision Points

### When to Retrain?
1. **No model exists** → Train new model
2. **Accuracy < 90%** → Retrain immediately
3. **Market conditions changed** → Retrain with adaptation
4. **Reflection agent recommends** → Retrain with adjustments
5. **Min interval passed (6h)** → Check and retrain if needed

### How to Adapt?
1. **High volatility** → Larger model (256 units), more dropout (0.3)
2. **Normal conditions** → Standard model (128 units), standard dropout (0.2)
3. **Adaptation needed** → Lower learning rate (0.0005), more epochs (150)

## 📊 Example Execution Flow

```python
# 1. User/System triggers training
agent = GRUTrainingAgent(enable_adaptive=True)
token = agent.train_model(market_token, onchain_token, "BTC", news_token)

# 2. System checks if retraining needed
#    → Model exists? Yes
#    → Accuracy? 85% (< 90%)
#    → Retrain needed: YES

# 3. Feature selection
#    → Combines market + on-chain data
#    → Excludes sentiment columns
#    → Selects 25 features

# 4. Market condition analysis
#    → Sentiment: "Extreme Greed"
#    → Volatility: "high"
#    → Adaptation: needed

# 5. Adaptive training
#    → hidden_size = 256 (high volatility)
#    → dropout = 0.3
#    → learning_rate = 0.0005 (adaptation needed)
#    → epochs = 150
#    → Generates and executes training script

# 6. Validation
#    → Test accuracy: 92%
#    → Validation passed: YES
#    → Save model

# 7. Continuous monitoring starts
#    → Checks every hour
#    → Monitors accuracy
#    → Triggers retraining if < 90%
```

## 🔄 Continuous Improvement Loop

```
Monitor → Check Accuracy → Market Conditions → Reflection Feedback
    │                                                      │
    │                                                      │
    ▼                                                      ▼
Accuracy < 90%? ────────────────→ Retrain with Adaptations
    │                                      │
    │                                      │
    ▼                                      ▼
Save Model ←─────────────────── Train & Validate
    │
    │
    ▼
Use for Predictions → Trading Agent → Reflection Agent
    │                                        │
    │                                        │
    └────────────────────────────────────────┘
              (Feedback Loop)
```

## 🎉 Summary

The system is **fully autonomous** and **self-improving**:
- ✅ Automatically collects data
- ✅ Selects optimal features (no sentiment)
- ✅ Trains models with adaptive hyperparameters
- ✅ Validates performance
- ✅ Auto-retrains when accuracy drops
- ✅ Continuously monitors and adapts
- ✅ Integrates with reflection agent for feedback

The entire pipeline runs end-to-end with minimal human intervention, ensuring models stay accurate and adapt to changing market conditions!

