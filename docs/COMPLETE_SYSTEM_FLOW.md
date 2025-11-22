# Complete End-to-End System Flow - Agentic GRU Training System

## 🎯 System Overview

A fully autonomous, self-improving ML pipeline that trains GRU models for cryptocurrency price prediction with advanced validation, feature gating, and comprehensive metrics visualization.

---

## 📊 Complete Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        PHASE 1: DATA COLLECTION                          │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │                               │
        ┌───────────▼──────────┐      ┌────────────▼──────────┐
        │   Market Agent       │      │   On-Chain Agent     │
        │   - OHLCV data       │      │   - Blockchain data │
        │   - Technical        │      │   - Network metrics │
        │     indicators       │      │   - Transactions    │
        │   - Volume           │      │   - Hash rate       │
        └───────────┬──────────┘      └────────────┬──────────┘
                    │                               │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Parquet Storage             │
                    │   data/raw/market/{symbol}/   │
                    │   data/raw/onchain/{symbol}/  │
                    └───────────────┬───────────────┘
                                    │
┌─────────────────────────────────────────────────────────────────────────┐
│                    PHASE 2: AGENTIC TRAINING PIPELINE                    │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Step 1: Check Retraining   │
                    │   - Model exists?            │
                    │   - Accuracy >= 90%?         │
                    │   - Min interval (6h)?       │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Step 2: Feature Selection   │
                    │   - Combine market + on-chain│
                    │   - EXCLUDE sentiment         │
                    │   - Statistical selection    │
                    │   - Select top 20-30 features │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Step 3: Market Analysis     │
                    │   - Get sentiment (adaptation)│
                    │   - Reflection feedback      │
                    │   - Assess volatility        │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Step 4: Adaptive Training   │
                    │   - Adjust hyperparameters    │
                    │   - Generate training script  │
                    │   - Execute training          │
                    │   - Save model + metrics      │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Step 5: Model Validation     │
                    │   - Check accuracy             │
                    │   - Verify >= 90% threshold    │
                    │   - Provide recommendations   │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Step 6: K-Fold Validation   │
                    │   - Time-series splits        │
                    │   - 5-fold cross-validation   │
                    │   - Distribution statistics   │
                    │   - Train/test comparisons    │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Step 7: Rolling Window       │
                    │   - Generate rolling windows  │
                    │   - Evaluate stability        │
                    │   - Calculate stability score │
                    │   - Track MSE/MAE across time │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Step 8: Feature Importance  │
                    │   - Gradient-based importance │
                    │   - Permutation importance    │
                    │   - Gate unimportant features │
                    │   - Generate importance report│
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Step 9: Save Metrics        │
                    │   - comprehensive_metrics.json│
                    │   - All validation results    │
                    │   - K-Fold distributions      │
                    │   - Stability scores          │
                    │   - Feature importance        │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Step 10: Generate Notebook   │
                    │   - metrics_notebook.ipynb    │
                    │   - Interactive visualizations│
                    │   - Charts and graphs          │
                    │   - Model summary             │
                    └───────────────┬───────────────┘
                                    │
┌─────────────────────────────────────────────────────────────────────────┐
│                    PHASE 3: CONTINUOUS MONITORING                       │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   GRU Monitor Service          │
                    │   - Check every hour          │
                    │   - Monitor accuracy          │
                    │   - Review market conditions  │
                    │   - Check reflection feedback │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Auto-Retrain if Needed      │
                    │   - Accuracy < 90%?           │
                    │   - Market conditions changed?│
                    │   - Reflection recommends?    │
                    └───────────────┬───────────────┘
                                    │
                                    ▼
                            [Back to Step 1]
```

---

## 🔄 Detailed Step-by-Step Process

### **PHASE 1: Data Collection** (Automatic, Continuous)

#### Step 1.1: Market Data Collection
```python
MarketAgent.collect_data(symbol="BTC")
├── Fetches OHLCV data from APIs
├── Calculates technical indicators:
│   ├── SMA (Simple Moving Average) - 20, 50, 200 periods
│   ├── RSI (Relative Strength Index)
│   ├── MACD (Moving Average Convergence Divergence)
│   ├── Bollinger Bands
│   ├── ATR (Average True Range)
│   └── Volume SMA
├── Stores in Parquet: data/raw/market/BTC/
└── Returns MarketAgentToken
```

#### Step 1.2: On-Chain Data Collection
```python
OnChainAgent.collect_data(symbol="BTC")
├── Fetches blockchain metrics:
│   ├── Network hash rate
│   ├── Active addresses
│   ├── Transaction volumes
│   ├── Mining difficulty
│   ├── Exchange flows
│   └── Other on-chain metrics
├── Stores in Parquet: data/raw/onchain/BTC/
└── Returns OnChainAgentToken
```

#### Step 1.3: News Data Collection (Adaptation Only)
```python
NewsAgent.collect_data(symbol="BTC")
├── Scrapes news from multiple sources
├── Analyzes sentiment using FinBERT
├── Aggregates sentiment scores
├── Used ONLY for hyperparameter adaptation
└── NOT included in training features
```

---

### **PHASE 2: Agentic Training Pipeline** (Triggered)

#### Step 2.1: Entry Point
```python
# From main.py or API endpoint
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

#### Step 2.2: Check Retraining Need
```python
def _should_retrain(symbol, force_retrain):
    ├── Check if model exists
    │   └── If not → return True (need to train)
    ├── Check last retrain time
    │   └── If < 6 hours ago → return False (too soon)
    ├── Check current accuracy
    │   └── If < 90% → return True (need retraining)
    └── Return decision
```

**Decision Logic:**
- ✅ No model → Train
- ✅ Accuracy < 90% → Retrain
- ✅ Market conditions changed → Retrain
- ✅ Reflection agent recommends → Retrain
- ✅ Min interval (6h) passed → Check and retrain if needed

#### Step 2.3: Feature Selection (Agentic)
```python
def _select_features(market_token, onchain_token, symbol):
    ├── Combine market + on-chain data
    ├── Add technical indicators
    ├── EXCLUDE sentiment columns
    │   └── Drop all columns with "sentiment" in name
    ├── Feature Selection Agent:
    │   ├── Analyzes available features
    │   ├── Uses statistical methods:
    │   │   ├── Mutual Information (default)
    │   │   ├── Correlation
    │   │   └── F-Regression
    │   └── Selects top 20-30 features
    ├── Final filter: Remove any sentiment features
    └── Return selected features list
```

**Example Selected Features:**
- Market: `close`, `volume`, `high`, `low`, `open`
- Indicators: `sma_20`, `sma_50`, `rsi`, `macd`, `bollinger_upper`, `bollinger_lower`, `atr`
- On-Chain: `network_hash_rate`, `active_addresses`, `transaction_volume`, `mining_difficulty`

#### Step 2.4: Market Condition Analysis
```python
def _analyze_market_conditions(symbol, news_token):
    ├── Get market sentiment (for adaptation only)
    ├── Get reflection agent feedback:
    │   ├── Win rate
    │   ├── Trading performance
    │   ├── Errors and opportunities
    │   └── Adaptation recommendations
    ├── Assess market volatility:
    │   └── High if > 50 news articles
    └── Return market conditions dict:
        ├── sentiment: "Neutral" | "Extreme Fear" | "Extreme Greed"
        ├── market_volatility: "high" | "normal"
        └── adaptation_needed: True | False
```

#### Step 2.5: Adaptive Training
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
# Generated: train_gru_BTC_20251122_143000.py

1. Load Data
   ├── market_df = load_market_data("BTC", "market")
   ├── onchain_df = load_market_data("BTC", "onchain")
   └── EXCLUDE sentiment columns

2. Date-Based Splits
   ├── Train: 2025-01-01 to 2025-08-10 (70%)
   ├── Val: 2025-08-11 to 2025-09-20 (15%)
   └── Test: 2025-09-21 to 2025-10-31 (15%)

3. Prepare Sequences
   ├── Sequence length: 60 timesteps
   ├── Scale features (MinMaxScaler)
   └── Create train/val/test datasets

4. Train GRU Model
   ├── Architecture: GRU(128/256, 2 layers, dropout)
   ├── Optimizer: Adam
   ├── Learning rate scheduler
   ├── Early stopping on validation loss
   └── Save best model

5. Evaluate on Test Set
   ├── Calculate test loss (MSE)
   ├── Calculate test MAE
   └── Calculate test accuracy (% within 2%)

6. Save Artifacts
   ├── Model: gru_best_model_BTC_25.pth
   ├── Metrics: training_metrics_BTC.json
   └── Scalers: included in checkpoint
```

#### Step 2.6: Model Validation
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

**Validation Check:**
- ✅ Accuracy >= 90% → Pass, continue
- ❌ Accuracy < 90% → Retrain with adjustments

#### Step 2.7: K-Fold Cross-Validation
```python
def _perform_kfold_validation(...):
    ├── Initialize TimeSeriesKFold (5 folds)
    ├── Generate time-series splits
    ├── Calculate distributions for each fold:
    │   ├── Train set: mean, std, min, max
    │   └── Test set: mean, std, min, max
    └── Return fold distributions
```

**Output:**
```json
{
  "fold_1": {
    "train": {"size": 200, "target_mean": 50000, "target_std": 5000},
    "test": {"size": 50, "target_mean": 52000, "target_std": 5500}
  },
  ...
}
```

#### Step 2.8: Rolling Window Stability
```python
def _evaluate_rolling_stability(...):
    ├── Load trained model
    ├── Initialize RollingWindowValidator:
    │   ├── window_size: 120 timesteps
    │   ├── step_size: 30 timesteps
    │   └── min_train_size: 100
    ├── Generate rolling windows
    ├── Evaluate model on each window:
    │   ├── Calculate MSE
    │   ├── Calculate MAE
    │   └── Calculate MAPE
    └── Calculate stability score
```

**Stability Metrics:**
- Stability Score: Higher = more stable (0-1)
- Mean MSE across windows
- Std MSE (lower = more stable)
- Mean MAE across windows

#### Step 2.9: Feature Importance Analysis
```python
def _analyze_feature_importance(...):
    ├── Load trained model
    ├── Prepare test sequences
    ├── Calculate gradient importance:
    │   ├── Forward pass with gradients
    │   ├── Calculate mean absolute gradients
    │   └── Rank features by importance
    ├── Feature Gating:
    │   ├── Normalize importance scores
    │   ├── Gate features below threshold (0.01)
    │   └── Separate kept vs gated features
    └── Generate importance report
```

**Output:**
```json
{
  "importance_scores": {
    "close": 0.123456,
    "volume": 0.098765,
    "sma_20": 0.087654,
    ...
  },
  "top_features": ["close", "volume", "sma_20", ...],
  "kept_features": [...],
  "gated_features": [...]
}
```

#### Step 2.10: Save Comprehensive Metrics
```python
def _save_comprehensive_metrics(...):
    ├── Combine all metrics:
    │   ├── Validation results
    │   ├── K-Fold distributions
    │   ├── Rolling window stability
    │   └── Feature importance
    └── Save to: comprehensive_metrics_BTC.json
```

#### Step 2.11: Generate Metrics Notebook
```python
def _generate_metrics_notebook(...):
    ├── Create Jupyter notebook structure
    ├── Add cells for:
    │   ├── 1. Validation Metrics (bar charts)
    │   ├── 2. K-Fold Distributions (bar/box plots)
    │   ├── 3. Rolling Window Stability (line plots)
    │   ├── 4. Feature Importance (horizontal bar chart)
    │   └── 5. Model Summary (text)
    └── Save to: metrics_notebook_BTC.ipynb
```

**Notebook Sections:**
1. **Validation Metrics**: Accuracy, Loss, MAE bar charts
2. **K-Fold Distributions**: Train/test distributions across folds
3. **Rolling Window Stability**: MSE/MAE trends with std bands
4. **Feature Importance**: Top 20 features with importance scores
5. **Model Summary**: Comprehensive text summary

---

### **PHASE 3: Continuous Monitoring** (Background)

#### Step 3.1: GRU Monitor Service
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
│   └── Trigger adaptive training (back to Step 2.1)
└── Continue monitoring
```

#### Step 3.2: Reflection Agent Integration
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

---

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
    ├── Date-based splits (70/15/15)
    ├── Sequence creation (60 timesteps)
    ├── Scaling (MinMaxScaler)
    └── GRU training

Validation & Analysis
    │
    ├── Model validation (accuracy check)
    ├── K-Fold cross-validation
    ├── Rolling window stability
    └── Feature importance analysis

Model Artifacts
    │
    ├── Model: data/models/gru/gru_best_model_BTC_25.pth
    ├── Metrics: data/models/gru/training_metrics_BTC.json
    ├── Comprehensive: data/models/gru/comprehensive_metrics_BTC.json
    ├── Notebook: data/models/gru/metrics_notebook_BTC.ipynb
    └── Script: data/models/gru/train_gru_BTC_*.py

Inference
    │
    ├── Load model checkpoint
    ├── Prepare input sequence (last 60 timesteps)
    ├── Scale features
    └── Predict price
```

---

## 🎯 Key Decision Points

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

---

## 📊 Example Execution Flow

### Scenario: Training a new BTC model

```python
# 1. User/System triggers training
agent = GRUTrainingAgent(enable_adaptive=True)
token = agent.train_model(market_token, onchain_token, "BTC", news_token)

# 2. System checks if retraining needed
#    → Model exists? No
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

# 7. K-Fold validation
#    → 5 folds generated
#    → Distribution statistics calculated
#    → All folds show consistent performance

# 8. Rolling window stability
#    → 10 windows evaluated
#    → Stability score: 0.85
#    → Mean MSE: 0.001234, Std: 0.000123

# 9. Feature importance
#    → Top feature: "close" (0.123456)
#    → 20 features kept, 5 gated
#    → Importance report generated

# 10. Save metrics
#     → comprehensive_metrics_BTC.json saved
#     → All validation results stored

# 11. Generate notebook
#     → metrics_notebook_BTC.ipynb created
#     → Interactive visualizations ready

# 12. Continuous monitoring starts
#     → Checks every hour
#     → Monitors accuracy
#     → Triggers retraining if < 90%
```

---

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
    │                                      │
    │                                      │
    ▼                                      ▼
K-Fold Validation ←─────────── Rolling Window Stability
    │                                      │
    │                                      │
    ▼                                      ▼
Feature Importance ←─────────── Generate Notebook
    │                                      │
    │                                      │
    ▼                                      ▼
Use for Predictions → Trading Agent → Reflection Agent
    │                                        │
    │                                        │
    └────────────────────────────────────────┘
              (Feedback Loop)
```

---

## 📈 Output Files

After successful training, the system generates:

1. **Model Checkpoint**
   - `data/models/gru/gru_best_model_{symbol}_{n_features}.pth`
   - Contains: model state, scalers, config

2. **Training Metrics**
   - `data/models/gru/training_metrics_{symbol}.json`
   - Contains: loss, accuracy, MAE

3. **Comprehensive Metrics**
   - `data/models/gru/comprehensive_metrics_{symbol}.json`
   - Contains: validation, K-Fold, stability, feature importance

4. **Visualization Notebook**
   - `data/models/gru/metrics_notebook_{symbol}.ipynb`
   - Interactive Jupyter notebook with all visualizations

5. **Training Script**
   - `data/models/gru/train_gru_{symbol}_{timestamp}.py`
   - Reproducible training script

---

## 🎉 Summary

The complete system flow includes:

1. ✅ **Data Collection**: Automatic market and on-chain data collection
2. ✅ **Feature Selection**: Agentic selection with sentiment exclusion
3. ✅ **Adaptive Training**: Hyperparameter adaptation based on conditions
4. ✅ **Model Validation**: Accuracy checking (>= 90% threshold)
5. ✅ **K-Fold Validation**: Time-series cross-validation with distributions
6. ✅ **Rolling Window Stability**: Model consistency evaluation
7. ✅ **Feature Importance**: Gradient-based importance with gating
8. ✅ **Metrics Saving**: Comprehensive JSON metrics file
9. ✅ **Notebook Generation**: Interactive visualization notebook
10. ✅ **Continuous Monitoring**: Background monitoring and auto-retraining

**The entire system runs end-to-end autonomously with comprehensive validation and visualization!**

