# Tokens Directory

This directory defines the structured data objects passed between agents.

## Files

- **`definitions.py`**
  - **Purpose**: Defines the "Token" classes that encapsulate analysis results.
  - **Key Classes**:
    - `MarketToken`: Contains price data, technical indicators (`RSI`, `MACD`), and signal strength.
    - `NewsToken`: Contains summarized articles, sentiment scores, and dominant narrative.
    - `OnChainToken`: Contains network metrics (hashrate, gas) and computed regime.
    - `TradingToken`: The final output containing the trade decision (`BUY`/`SELL`), confidence, and reasoning.
