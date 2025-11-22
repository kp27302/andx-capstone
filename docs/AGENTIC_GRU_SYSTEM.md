# Fully Agentic GRU Training System

## Overview
A comprehensive agentic GRU training system with adaptive learning, feature selection, and self-improvement capabilities. The system automatically monitors accuracy, adapts to market conditions, and retrains when needed.

## Key Features

### 1. **Fully Agentic Training Pipeline**
- **Feature Selection Agent**: Selects optimal features using statistical methods (mutual information, correlation, F-regression)
- **Training Agent**: Writes and executes PyTorch training scripts with optimal hyperparameters
- **Validation Agent**: Validates model performance and provides improvement recommendations
- **Adaptive Learning Agent**: Monitors accuracy and triggers retraining when needed

### 2. **Adaptive Learning & Self-Improvement**
- **Accuracy Monitoring**: Continuously monitors model accuracy
- **Auto-Retraining**: Automatically retrains when accuracy drops below 90%
- **Market Adaptation**: Adapts to changing market conditions based on sentiment and reflection agent feedback
- **Self-Training Loop**: Continuously improves based on performance metrics

### 3. **Feature Selection**
- Statistical feature selection (mutual information, correlation, F-regression)
- Feature importance analysis
- Dynamic feature adaptation based on market conditions

### 4. **Market Condition Integration**
- **Sentiment Analysis**: Uses market sentiment to adjust training parameters
- **Reflection Agent Feedback**: Incorporates trading performance feedback
- **Volatility Adaptation**: Adjusts model complexity based on market volatility

### 5. **Continuous Monitoring**
- Background monitoring service
- Periodic accuracy checks
- Automatic retraining triggers

## Architecture

```
AgenticGRUSystem
├── FeatureSelectionAgent (selects optimal features)
├── TrainingAgent (writes and executes training scripts)
├── ValidationAgent (validates model performance)
└── AdaptiveLearningAgent (monitors and triggers retraining)

GRUMonitor
└── Continuous monitoring and auto-retraining service
```

## Usage

### Basic Usage (Adaptive Learning Enabled)

```python
from app.agents.gru_training_agent import GRUTrainingAgent

# Enable adaptive learning
agent = GRUTrainingAgent(use_agentic=True, enable_adaptive=True)

# Train with adaptive learning
token = agent.train_model(
    market_token=market_token,
    onchain_token=onchain_token,
    symbol="BTC",
    news_token=news_token,
    enable_adaptive_learning=True
)
```

### Advanced Usage (Full Agentic System)

```python
from app.agents.agentic_gru_system import AgenticGRUSystem

system = AgenticGRUSystem()

# Full adaptive training pipeline
token = system.train_with_adaptive_learning(
    market_token=market_token,
    onchain_token=onchain_token,
    news_token=news_token,
    symbol="BTC"
)

# Continuous monitoring
result = system.monitor_and_adapt(
    symbol="BTC",
    market_token=market_token,
    onchain_token=onchain_token,
    news_token=news_token
)
```

### Continuous Monitoring

```python
from app.utils.gru_monitor import GRUMonitor
import asyncio

monitor = GRUMonitor()

async def start_monitoring():
    await monitor.start_monitoring(
        symbol="BTC",
        get_market_token_fn=lambda s: market_token,
        get_onchain_token_fn=lambda s: onchain_token,
        get_news_token_fn=lambda s: news_token
    )

# Run in background
asyncio.create_task(start_monitoring())
```

## Training Pipeline Steps

1. **Check Retraining Need**
   - Verifies if model exists
   - Checks accuracy threshold (90%)
   - Validates minimum retrain interval (6 hours)

2. **Feature Selection**
   - Analyzes available features
   - Uses statistical methods to select top 20-30 features
   - Considers market indicators, on-chain metrics, technical indicators

3. **Market Condition Analysis**
   - Gets market sentiment
   - Retrieves reflection agent feedback
   - Assesses market volatility

4. **Adaptive Training**
   - Adjusts hyperparameters based on market conditions:
     - High volatility → Larger model (256 hidden units), more dropout (0.3)
     - Normal volatility → Standard model (128 hidden units), standard dropout (0.2)
     - Adaptation needed → Lower learning rate (0.0005), more epochs (150)

5. **Model Validation**
   - Evaluates test accuracy
   - Checks if accuracy >= 90%
   - Provides improvement recommendations

6. **Auto-Retraining**
   - If accuracy < 90%, retrains with adjustments
   - Iterates until accuracy threshold is met

## Configuration

### Accuracy Threshold
```python
ACCURACY_THRESHOLD = 90.0  # Minimum accuracy percentage
```

### Retrain Interval
```python
MIN_RETRAIN_INTERVAL_HOURS = 6  # Minimum time between retraining attempts
```

### Monitoring Interval
```python
check_interval_seconds = 3600  # Check every hour
```

## Integration with Reflection Agent

The system integrates with the reflection agent to:
- Get trading performance feedback
- Identify when traders are failing
- Adapt to market needs
- Generate improvement recommendations

```python
reflection_feedback = AdaptiveTrainingTools.get_reflection_feedback(symbol)
if reflection_feedback.get("needs_adaptation"):
    # Trigger adaptive retraining
    system.train_with_adaptive_learning(...)
```

## Market Sentiment Integration

The system uses market sentiment to:
- Adjust model complexity
- Modify training parameters
- Trigger retraining in volatile conditions

```python
sentiment = AdaptiveTrainingTools.get_market_sentiment(symbol)
if sentiment.get("sentiment") == "Extreme Fear" or sentiment.get("sentiment") == "Extreme Greed":
    # High volatility - use larger model
    hidden_size = 256
    dropout = 0.3
```

## Feature Selection Methods

1. **Mutual Information** (default)
   - Measures dependency between features and target
   - Good for non-linear relationships

2. **F-Regression**
   - Statistical F-test
   - Good for linear relationships

3. **Correlation**
   - Simple correlation coefficient
   - Fast and interpretable

## Model Architecture Adaptation

Based on market conditions:

| Condition | Hidden Size | Dropout | Learning Rate | Epochs |
|-----------|-------------|---------|---------------|--------|
| High Volatility | 256 | 0.3 | 0.001 | 100 |
| Normal | 128 | 0.2 | 0.001 | 100 |
| Adaptation Needed | 128 | 0.2 | 0.0005 | 150 |

## Monitoring & Auto-Retraining

The system continuously monitors:
- Model accuracy
- Market conditions
- Reflection agent feedback
- Trading performance

When any of these indicate retraining is needed:
- Accuracy < 90%
- Market conditions changed significantly
- Reflection agent recommends adaptation
- Traders are failing consistently

The system automatically:
1. Selects new features
2. Adjusts hyperparameters
3. Retrains the model
4. Validates performance
5. Deploys if accuracy >= 90%

## Error Handling

- Graceful fallback to direct training if agentic training fails
- Correlation-based feature selection if sklearn unavailable
- Model loading with proper error handling
- Retry logic for failed training attempts

## Performance Metrics

The system tracks:
- Test accuracy (target: >= 90%)
- Test loss (MSE)
- Test MAE (Mean Absolute Error)
- Training history
- Feature importance scores

## Files

- `app/agents/agentic_gru_system.py`: Main agentic system
- `app/utils/gru_monitor.py`: Continuous monitoring service
- `app/agents/gru_training_agent.py`: Enhanced with adaptive learning support

## Benefits

1. **Autonomous Operation**: System trains and improves itself
2. **Market Adaptation**: Adapts to changing market conditions
3. **High Accuracy**: Maintains >= 90% accuracy through auto-retraining
4. **Feature Optimization**: Automatically selects best features
5. **Self-Improvement**: Continuously learns from performance feedback
6. **Reflection Integration**: Uses trading feedback for adaptation

## Next Steps

1. Add experiment tracking (MLflow, Weights & Biases)
2. Implement hyperparameter optimization
3. Add ensemble model support
4. Integrate with real-time trading feedback
5. Add model versioning and rollback capabilities

