# Utils Directory

This directory contains shared utilities, helper classes, and external integrations used across the application.

## Files

- **`backtest_tool.py`**
  - **Purpose**: Implements the backtesting engine.
  - **Use**: Runs historical checks on strategies to validate signals before they are surfaced to the user.

- **`caching.py`**
  - **Purpose**: Unified caching layer.
  - **Use**: Manages both Redis (high-performance shared cache) and in-memory caching for data and model states.

- **`chat_utility.py`**
  - **Purpose**: Helpers for chat formatting and interaction.
  - **Use**: Manages conversation context and formatting responses for the frontend.

- **`data_clients.py`**
  - **Purpose**: Unified external API client manager.
  - **Use**: Wrappers for CoinGecko, LiveCoinWatch, Ankr, and Fear&Greed APIs.

- **`data_validator.py`**
  - **Purpose**: Data integrity checking.
  - **Use**: Validates schemas of incoming data to prevent pipeline failures.

- **`deepseek_client.py`**
  - **Purpose**: Specialized client for the DeepSeek LLM.
  - **Use**: Handles formatting prompts specifically for DeepSeek's architecture.

- **`mem0_manager.py`**
  - **Purpose**: Manages long-term memory (Mem0).
  - **Use**: Stores and retrieves user preferences and conversation history.

- **`monitoring.py`**
  - **Purpose**: System health monitoring.
  - **Use**: Tracks latency, error rates, and resource usage.

- **`news_scraper.py`**
  - **Purpose**: Web scraping utility.
  - **Use**: Fetches and parses crypto news from various sources.

- **`task_queue.py`**
  - **Purpose**: Async task manager.
  - **Use**: Handles parallel execution of agent tasks (e.g., running Market and News agents simultaneously).

- **`toon_encoder.py`**
  - **Purpose**: Custom JSON encoder.
  - **Use**: Handles serialization of the internal "TOON" data format used for structured agent communication.
