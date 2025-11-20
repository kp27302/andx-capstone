# Setup Guide

## Prerequisites

1. **Python 3.11+**
2. **Node.js 18+**
3. **Redis** (for caching)
4. **PostgreSQL** (optional, for metadata storage)
5. **API Keys**:
   - OpenAI API key (for CrewAI agents)
   - DeepSeek API key (for R1 model)
   - LiveCoinWatch API key (for market/on-chain data)
   - Mem0 API key (for memory management)

## Backend Setup

1. **Navigate to backend directory**:
```bash
cd backend
```

2. **Create virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**:
```bash
cp .env.example .env
# Edit .env with your API keys
```

5. **Start Redis** (if not running):
```bash
redis-server
```

6. **Run the FastAPI server**:
```bash
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`

## Frontend Setup

1. **Navigate to frontend directory**:
```bash
cd frontend
```

2. **Install dependencies**:
```bash
npm install
```

3. **Set up environment variables**:
```bash
cp .env.example .env.local
# Edit .env.local with API URL
```

4. **Run the development server**:
```bash
npm run dev
```

The frontend will be available at `http://localhost:3000`

## Data Collection

1. **Collect historical data**:
```bash
cd backend
python scripts/collect_data.py
```

This will collect market, on-chain, and news data for BTC and ETH.

## Model Training

1. **Train GRU models**:
```bash
cd backend
python scripts/train_models.py
```

This will train GRU models for BTC and ETH using the collected data.

## Usage

1. **Start backend**: `uvicorn main:app --reload` (from backend directory)
2. **Start frontend**: `npm run dev` (from frontend directory)
3. **Access application**: Open `http://localhost:3000` in your browser
4. **Use chat interface**: Ask questions, get trading recommendations

## API Endpoints

- `GET /` - API information
- `GET /health` - Health check
- `GET /api/data-config` - Data configuration
- `POST /api/chat` - Chat endpoint
- `POST /api/trading/recommendation` - Get trading recommendation
- `POST /api/agents/market` - Collect market data
- `POST /api/agents/onchain` - Collect on-chain data
- `POST /api/agents/news` - Collect news
- `POST /api/models/train` - Train GRU model
- `GET /api/metrics` - System metrics
- `WS /ws` - WebSocket for real-time updates

## Troubleshooting

1. **Redis connection error**: Make sure Redis is running
2. **API key errors**: Check your `.env` file
3. **Model training errors**: Ensure data has been collected first
4. **Frontend connection errors**: Check `NEXT_PUBLIC_API_URL` in `.env.local`

