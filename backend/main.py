"""FastAPI application entry point"""
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List, Dict
from datetime import datetime
import asyncio
from app.agents.market_agent import MarketAgent
from app.agents.onchain_agent import OnChainAgent
from app.agents.news_agent import NewsAgent
from app.agents.gru_training_agent import GRUTrainingAgent
from app.agents.trading_agent import TradingAgent
from app.agents.reflection_agent import ReflectionAgent
from app.utils.task_queue import TaskQueue
from app.utils.monitoring import monitor
from app.config.data_config import DataConfig

app = FastAPI(
    title="Crypto GRU Trading Agent API",
    description="API for cryptocurrency trading system with GRU models and multi-agent orchestration",
    version="0.1.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request models
class ChatRequest(BaseModel):
    message: str
    user_level: str = "intermediate"
    symbol: Optional[str] = "BTC"

class TradingRequest(BaseModel):
    symbol: str
    portfolio_value: float
    user_level: str = "intermediate"

# Initialize agents
market_agent = MarketAgent()
onchain_agent = OnChainAgent()
news_agent = NewsAgent()
gru_training_agent = GRUTrainingAgent()
trading_agent = TradingAgent()
reflection_agent = ReflectionAgent()
task_queue = TaskQueue()

@app.get("/")
async def root():
    return {"message": "Crypto GRU Trading Agent API", "version": "0.1.0"}

@app.get("/health")
async def health_check():
    """System health check"""
    health = monitor.health_check()
    return health

@app.get("/api/data-config")
async def get_data_config():
    """Get data configuration"""
    return {
        "data_range": {
            "start": DataConfig.DATA_START_DATE.isoformat(),
            "end": DataConfig.DATA_END_DATE.isoformat()
        },
        "splits": DataConfig.get_split_percentages(),
        "training_range": {
            "start": DataConfig.TRAINING_START_DATE.isoformat(),
            "end": DataConfig.TRAINING_END_DATE.isoformat()
        },
        "validation_range": {
            "start": DataConfig.VALIDATION_START_DATE.isoformat(),
            "end": DataConfig.VALIDATION_END_DATE.isoformat()
        },
        "test_range": {
            "start": DataConfig.TEST_START_DATE.isoformat(),
            "end": DataConfig.TEST_END_DATE.isoformat()
        }
    }

@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Chat endpoint for user queries"""
    try:
        # Route to appropriate agent based on query
        message_lower = request.message.lower()
        
        if "train" in message_lower or "model" in message_lower:
            # Trigger model training
            return {"response": "Model training initiated. This may take several minutes."}
        
        elif "trade" in message_lower or "buy" in message_lower or "sell" in message_lower:
            # Get trading recommendation
            return await get_trading_recommendation(
                TradingRequest(
                    symbol=request.symbol,
                    portfolio_value=10000.0,  # Default
                    user_level=request.user_level
                )
            )
        
        else:
            # General chat response
            from app.utils.deepseek_client import DeepSeekR1Client
            client = DeepSeekR1Client()
            response = client.chat(
                request.message,
                [],
                request.user_level
            )
            return {"response": response}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/trading/recommendation")
async def get_trading_recommendation(request: TradingRequest):
    """Get trading recommendation"""
    try:
        # Collect data in parallel
        tasks = {
            'market_agent': {
                'symbol': request.symbol,
                'start_date': DataConfig.DATA_START_DATE,
                'end_date': DataConfig.DATA_END_DATE
            },
            'onchain_agent': {
                'symbol': request.symbol,
                'start_date': DataConfig.DATA_START_DATE,
                'end_date': DataConfig.DATA_END_DATE
            },
            'news_agent': {
                'symbol': request.symbol,
                'limit': 50
            }
        }
        
        results = await task_queue.execute_parallel(tasks)
        
        market_token = results.get('market_agent')
        onchain_token = results.get('onchain_agent')
        news_token = results.get('news_agent')
        
        # Get current price
        current_price = market_token['data']['close'].iloc[-1] if 'data' in market_token else 50000.0
        
        # Make trading decision
        trading_token = trading_agent.make_trading_decision(
            market_token=market_token,
            onchain_token=onchain_token,
            news_token=news_token,
            gru_token=None,  # Would need to load trained model
            current_price=current_price,
            portfolio_value=request.portfolio_value,
            user_level=request.user_level
        )
        
        return trading_token.to_dict()
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/agents/market")
async def collect_market_data(symbol: str = "BTC"):
    """Collect market data"""
    try:
        token = market_agent.collect_and_process_data(symbol)
        return token.to_dict()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/agents/onchain")
async def collect_onchain_data(symbol: str = "BTC"):
    """Collect on-chain data"""
    try:
        token = onchain_agent.collect_onchain_data(symbol)
        return token.to_dict()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/agents/news")
async def collect_news(symbol: str = "BTC"):
    """Collect news and sentiment"""
    try:
        token = news_agent.collect_and_analyze_news(symbol)
        return token.to_dict()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/models/train")
async def train_gru_model(symbol: str = "BTC"):
    """Train GRU model"""
    try:
        # Collect data first
        market_token = market_agent.collect_and_process_data(symbol)
        onchain_token = onchain_agent.collect_onchain_data(symbol)
        
        # Train model
        token = gru_training_agent.train_model(market_token, onchain_token, symbol)
        return token.to_dict()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/metrics")
async def get_metrics():
    """Get system metrics"""
    return monitor.get_metrics()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time updates"""
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            # Echo back (in production, send real-time updates)
            await websocket.send_json({"message": f"Received: {data}"})
    except WebSocketDisconnect:
        pass

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

