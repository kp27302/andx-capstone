# Crypto GRU Trading Agent

A production-grade cryptocurrency trading system using GRU neural networks, CrewAI multi-agent orchestration, Mem0 memory management, and TOON format for efficient LLM communication.

## Features

- **Multi-Agent Architecture**: Specialized CrewAI agents for market data, on-chain analytics, news sentiment, model training, and trading decisions
- **GRU Model**: Time series forecasting trained on Jan-Oct 2025 data with date-based train/val/test splits
- **XGBoost Validator**: Forecast validation and feature importance analysis
- **ATR-Based Position Sizing**: Dynamic position sizing with volatility protection
- **Risk Management**: Circuit breakers, correlation checks, portfolio risk limits
- **Reflection Agent**: Performance evaluation and statistically validated rule generation
- **DeepSeek R1 Integration**: User-level adapted chatbot (Beginner/Intermediate/Expert)
- **Interactive Chat UI**: Single chat interface with embedded charts and trading actions
- **Data Validation**: Quality checks and anomaly detection
- **Multi-Layer Caching**: Redis + memory cache for performance
- **Comprehensive Monitoring**: Metrics, logging, and health checks

## Architecture

```
Frontend (Next.js) → Backend (FastAPI) → CrewAI Agents → ML Models → Trading Decisions
```

## Data Configuration

- **Collection Period**: January 1 - October 31, 2025
- **Training Split**:
  - Training: Jan 1 - Aug 10, 2025 (70%)
  - Validation: Aug 11 - Sep 20, 2025 (15%)
  - Test: Sep 21 - Oct 31, 2025 (15%)

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+
- Redis
- PostgreSQL (optional, for metadata)
- TimescaleDB (optional, for time-series data)

### Installation

#### Option 1: Automated Setup (Recommended)

Run the setup script which will:
- Create data directories
- Set up uv virtual environment
- Install all dependencies
- Copy .env.example to .env
- Set up frontend

```bash
# Run setup script
python setup_sandbox.py
```

#### Option 2: Manual Setup

1. **Backend Setup**:
```bash
cd backend

# Using uv (recommended)
uv venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -r requirements.txt

# Or using pip
pip install -r requirements.txt

# Copy environment file
cp .env.example .env
# Edit .env with your API keys
```

2. **Frontend Setup**:
```bash
cd frontend
npm install
cp .env.example .env.local
# Edit .env.local with API URLs
```

3. **Start Services**:
```bash
# Start Redis
redis-server

# Start Backend
cd backend
uvicorn main:app --reload

# Start Frontend
cd frontend
npm run dev
```

4. **Access Application**:
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

## Environment Variables

See `.env.example` for required environment variables:
- `OPENAI_API_KEY`: For CrewAI agents
- `DEEPSEEK_API_KEY`: For DeepSeek R1 chatbot
- `LIVECOINWATCH_API_KEY`: For market and on-chain data
- `MEM0_API_KEY`: For memory management
- Database URLs (PostgreSQL, Redis)

## Project Structure

```
crypto-gru-agent/
├── backend/          # Python backend (FastAPI, CrewAI, ML models)
├── frontend/         # Next.js frontend (React, TypeScript)
├── README.md         # This file
└── .env.example      # Environment variables template
```

## Usage

1. **Setup**: Run `python setup_sandbox.py` for automated setup
2. **Initialize Skills** (optional): Run `python backend/scripts/initialize_skills.py` to download scientific skills
3. **Data Collection**: Run `python backend/scripts/collect_data.py` to collect historical data
4. **Model Training**: Run `python backend/scripts/train_models.py` to train GRU models
5. **Trading**: Use the chat interface to get trading recommendations
6. **Monitoring**: Check `/api/health` for system status

### Scientific Skills

The system can optionally use scientific skills from the Claude Scientific Skills repository for enhanced data processing and model optimization. These skills are automatically downloaded during setup, but you can also initialize them separately:

```bash
python backend/scripts/initialize_skills.py
```

Available trading-relevant skills include:
- Time series analysis
- Statistical analysis
- Data preprocessing
- Feature engineering
- Model evaluation
- Risk analysis
- Financial modeling
- Sentiment analysis
- Data visualization

## Quick Start with UV

If you have `uv` installed (recommended for faster package management):

**Linux/Mac:**
```bash
cd backend
chmod +x setup_uv.sh
./setup_uv.sh
```

**Windows:**
```powershell
cd backend
.\setup_uv.ps1
```

## Documentation

- [Architecture](./docs/architecture.md)
- [API Reference](./docs/api_reference.md)
- [Agent Guide](./docs/agent_guide.md)

## License

MIT License

