# Xore - Advanced Crypto Intelligence System

## Overview
Xore is an AI-driven cryptocurrency intelligence platform that combines **Market Analysis**, **On-Chain Metrics**, **News Sentiment**, and **Deep Learning Models** (GRU/Transformers) to provide actionable trading insights. The system features a multi-agent architecture (CrewAI) where specialized agents collaborate to analyze data and generate signals.

## 🚀 Key Features
- **Multi-Agent System**: Specialized agents for Market, On-Chain, News, and Trading logic.
- **Deep Learning**: Hybrid Transformer-GRU models for price prediction.
- **Real-Time Data**: Live integration with LiveCoinWatch, Ankr (On-Chain), and Google Search (News).
- **Interactive UI**: Next.js frontend with dynamic chat, real-time widgets, and educational "Learn Mode".
- **Local LLM Support**: Optimized for DeepSeek R1 and Llama 2 via vLLM.

---

## 📂 Repository Structure

### 1. Root Directory (`/home/ubuntu/Xore`)
- **`backend/`**: Core application logic (FastAPI, Agents, Models).
- **`frontend/`**: Next.js web application.
- **`backend_api.py`**: Entry point for the backend API.
- **`start_all.sh`**: Master startup script for all services (Backend, Frontend, vLLM).
- **`start_vllm.sh`**: Script to launch the vLLM model server.
- **`start_daemon.sh`**: Script to run background model maintenance daemons.

### 2. Backend (`backend/app`)
The core logic resides here.

#### **Agents (`backend/app/agents/`)**
- `market_agent.py`: Fetches technical indicators (RSI, MACD) and price history.
- `onchain_agent.py`: Analyzes blockchain metrics (Hashrate, Exchange Flows, Whales).
- `news_agent.py`: Scrapes and analyzes crypto news sentiment using FinBERT.
- `trading_agent.py`: Aggregates all signals to make Buy/Sell/Hold decisions.
- `learn_chat_agent.py`: Educational agent for quizzes and flashcards.

#### **Models (`backend/app/models/`)**
- `transformer_gru_model.py`: Hybrid deep learning architecture for price forecasting.
- `gru_model.py`: Base GRU implementation.
- `risk_manager.py`: Calculates position sizing and risk limits.
- `position_sizer.py`: Allocates capital based on confidence scores.

#### **Utilities (`backend/app/utils/`)**
- `deepseek_client.py`: Client for interacting with DeepSeek LLM (via vLLM/OpenAI API).
- `mem0_manager.py`: Memory management for agent context and user history.
- `ankr_client.py`: API client for Ankr on-chain data.
- `livecoinwatch_client.py`: API client for real-time market data.
- `chat_utility.py`: General chat wrapper for LLM interactions.
- `vllm_manager.py` / `vllm_wrapper.py`: Manages the local vLLM server instance.
- `monitoring.py`: Performance tracking and logging.

#### **API (`backend/app/api/`)**
- `routes/`: API endpoint definitions (likely defined here or in `main.py`).
- `price_endpoints.py`: Endpoints for fetching price data.
- `xp_endpoints.py`: Endpoints for user leveling/XP system.

#### **Config (`backend/app/config/`)**
- `settings.py`: Global application settings (API keys, paths).
- `agent_config.py`: Configuration for agent behaviors.

### 3. Frontend (`frontend/`)
A Next.js 14 application using TypeScript and Tailwind CSS.

- **`app/page.tsx`**: Main dashboard interactive component.
- **`app/api/`**: Next.js API routes (proxies).
- **`components/`**: Reusable UI components.
    - `agents/`: Agent-specific UI views.
    - `charts/`: Price and metric visualization components.
    - `chat/`: Chat interface components.
    - `TutorialModal.tsx`: User onboarding modal.

### 4. Data (`backend/data/`)
- `raw/`: Raw CSV/JSON data storage.
- `models/`: Saved PyTorch/TensorFlow model weights (`.pth`, `.h5`).
- `memory/`: Vector store or persistent memory files.

---

## 🛠️ Usage

### Prerequisites
- Linux Environment with GPU support (CUDA).
- Python 3.10+
- Node.js 18+
- vLLM compatible GPU.

### Starting the System
Run the master script to start Backend, Frontend, and LLM Server:
```bash
./start_all.sh
```

### Accessing the App
- **Web UI**: [http://localhost:3000](http://localhost:3000)
- **API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🧪 Testing & Verification
- `test_chat_utility.py`: Verify LLM connectivity.
- `backend/notebooks/`: Jupyter notebooks for EDA and model training.

## 📝 Notes
- **Live Data**: The system uses **real** live data for price (LiveCoinWatch) and On-Chain metrics (Ankr).
- **Mocking**: Some news features may use mocked data if API quotas are exceeded or for speed during demos.
- **Asset Awareness**: The system dynamically handles BTC and ETH based on user input.
