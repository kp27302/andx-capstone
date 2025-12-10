# Config Directory

This directory handles application-wide configuration and settings management.

## Files

- **`agent_config.py`**
  - **Purpose**: Defines configuration for the LLM agents.
  - **Key Settings**: Model selection (DeepSeek, Llama3), lazy loading parameters, and temperature/max_tokens defaults.

- **`data_config.py`**
  - **Purpose**: Configuration for data fetching and processing.
  - **Key Settings**: Default date ranges (`DATA_START_DATE`), timeframes, and fallback capabilities.

- **`settings.py`**
  - **Purpose**: Global settings management using Pydantic.
  - **Key Settings**: Environment variables loading, validation, and consolidated access to application secrets.
