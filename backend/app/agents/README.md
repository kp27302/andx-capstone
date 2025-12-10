# Agents Directory

This directory contains the autonomous agents that power the Xore system. Each agent specializes in a specific domain of analysis or interaction.

## Files

- **`market_agent.py`**
  - **Purpose**: Analyzes market trend data, including price action, volume, and technical indicators.
  - **Key Functions**: Fetches historical data, computes technical indicators (RSI, MACD), and converts data into prompts for the LLM.

- **`news_agent.py`**
  - **Purpose**: Scrapes and analyzes cryptocurrency news to determine market sentiment.
  - **Key Functions**: uses `NewsScraper` to fetch articles, classifies sentiment (Bullish/Bearish/Neutral), and summarizes key events.

- **`onchain_agent.py`**
  - **Purpose**: Analyzes On-Chain metrics (blockchain data).
  - **Key Functions**: Fetches data like Hashrate, Gas Fees, Active Addresses, and Exchange Flows to determine network health and market regime.

- **`trading_agent.py`**
  - **Purpose**: The decision-making engine. It aggregates insights from Market, News, and OnChain agents.
  - **Key Functions**: Applies risk management rules, evaluates strategy signals, and outputs final `BUY`, `SELL`, or `HOLD` recommendations with confidence scores.
