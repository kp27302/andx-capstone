# Services Directory

This directory contains the business logic services that act as the backbone of the application, connecting agents, data, and the API.

## Files

- **`llm_service.py`**
  - **Purpose**: Unified interface for interacting with Large Language Models.
  - **Key Functions**:
    - Abstraction over local models (vLLM, Ollama) and cloud APIs (OpenAI).
    - `LLMService` class manages model loading and query execution.
    - `LLMWrapper` ensures a consistent API for agents.

- **`market_data_service.py`**
  - **Purpose**: Centralized service for fetching, formatting, and caching market data.
  - **Key Functions**:
    - `get_live_prices`: Fetches real-time prices for UI and agents.
    - `get_market_snapshot`: Aggregates price, volume, and sentiment.
    - Handles "UI-formatted" data (strings with $) vs "Agent-formatted" data (raw floats).

- **`model_daemon.py`**
  - **Purpose**: Background service to keep heavy LLMs loaded in VRAM.
  - **Key Functions**: Prevents reloading the model for every request, significantly reducing latency.

- **`xp_service.py`**
  - **Purpose**: Logic for the Gamification engine.
  - **Key Functions**: Calculates XP awards, handles leveling up logic, and tracks user progress.
