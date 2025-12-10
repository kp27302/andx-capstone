# Models Directory

This directory contains the core logic models (both machine learning and mathematical/financial).

## Files

- **`risk_management.py`**
  - **Purpose**: Consolidated module for risk control and position sizing.
  - **Key Classes**: 
    - `RiskManager`: Evaluates trade risk based on volatility and portfolio size.
    - `PositionSizer`: Calculates optimal position size (Kelly Criterion, Volatility Scaled).

- **`trading_strategies.py`**
  - **Purpose**: Collection of technical analysis strategies.
  - **Key Classes**:
    - `StrategySelector`: Analyzes market conditions to pick the best strategy (e.g., Trending vs. Ranging).
    - `BaseStrategy`, `ScalpingStrategy`, `TrendStrategy`, etc.: Implementation of specific signal logic.

- **`transformer_gru_model.py`**
  - **Purpose**: The Deep Learning prediction model.
  - **Key Classes**:
    - `TransformerGRUHybrid`: A PyTorch model combining Transformer attention mechanisms (for long-term dependencies) with GRU layers (for time-series processing) to predict price movements.

- **`__init__.py`**
  - Exports the key classes for easier importing throughout the app.
