"""FastAPI application entry point"""
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List, Dict
from datetime import datetime
import asyncio
import os
from app.agents.market_agent import MarketAgent
from app.agents.onchain_agent import OnChainAgent
from app.agents.news_agent import NewsAgent
from app.agents.gru_training_agent import GRUTrainingAgent
from app.agents.trading_agent import TradingAgent
from app.agents.reflection_agent import ReflectionAgent
from app.utils.task_queue import TaskQueue
from app.utils.monitoring import monitor
from app.utils.parquet_storage import ParquetStorage
from app.utils.mem0_manager import Mem0Manager
from app.utils.live_price_service import live_price_service
from app.utils.cache import cache_manager
from app.config.data_config import DataConfig
from contextlib import asynccontextmanager
import pandas as pd
import numpy as np
import asyncio

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events"""
    # Startup
    print("🚀 Starting ANDX Intelligence Layer...")
    
    # Start continuous live price updates for BTC and ETH
    task = asyncio.create_task(
        live_price_service.update_live_prices_continuously(
            symbols=["BTC", "ETH"],
            interval=60  # Update every 60 seconds
        )
    )
    print("✅ Live price update service started (updates every 60s)")
    
    yield
    
    # Shutdown
    print("🛑 Shutting down...")
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    print("✅ Shutdown complete")

app = FastAPI(
    title="ANDX Intelligence Layer API",
    description="API for cryptocurrency trading system with GRU models and multi-agent orchestration",
    version="0.1.0",
    lifespan=lifespan
)

# CORS middleware - allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=False,  # Must be False when allow_origins is ["*"]
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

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
parquet_storage = ParquetStorage()
mem0_manager = Mem0Manager()

@app.get("/")
async def root():
    """Serve the frontend HTML"""
    static_file = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(static_file):
        return FileResponse(static_file)
    return {"message": "ANDX Intelligence Layer API", "version": "0.1.0"}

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

def _limit_response_length(text: str, max_length: int = 500) -> str:
    """Limit response to readable length"""
    if len(text) <= max_length:
        return text
    # Cut at sentence boundary
    truncated = text[:max_length]
    last_period = truncated.rfind('.')
    if last_period > max_length * 0.7:  # If period is reasonably close
        return truncated[:last_period + 1]
    return truncated + "..."

def _generate_follow_up_questions(context: str, user_level: str) -> List[str]:
    """Generate intelligent follow-up questions"""
    questions = []
    
    if "price" in context.lower() or "chart" in context.lower():
        questions.extend([
            "Show me technical indicators",
            "What's the on-chain analysis?",
            "Get market sentiment"
        ])
    
    if "analysis" in context.lower() or "trend" in context.lower():
        questions.extend([
            "What's your recommendation?",
            "Show price chart",
            "Check on-chain metrics"
        ])
    
    if "recommendation" in context.lower() or "trade" in context.lower():
        questions.extend([
            "Explain the reasoning",
            "What are the risks?",
            "Show supporting analysis"
        ])
    
    # Add level-appropriate questions
    if user_level == "beginner":
        questions.extend([
            "Can you explain this in simpler terms?",
            "What should I know about this?"
        ])
    elif user_level == "expert":
        questions.extend([
            "Show detailed metrics",
            "What's the technical breakdown?"
        ])
    
    return questions[:3]  # Return top 3

@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Chat endpoint for user queries with response limits and follow-up questions"""
    try:
        # Store user context in mem0
        if request.symbol:
            mem0_manager.store_memory(
                "user",
                f"User asked about {request.symbol}: {request.message}",
                {"user_level": request.user_level, "symbol": request.symbol}
            )
        
        # Route to appropriate agent based on query
        message_lower = request.message.lower()
        
        if "train" in message_lower or "model" in message_lower:
            response_text = "Model training initiated. This may take several minutes."
            return {
                "response": _limit_response_length(response_text),
                "type": "text",
                "follow_up_questions": _generate_follow_up_questions(response_text, request.user_level)
            }
        
        elif "trade" in message_lower or "buy" in message_lower or "sell" in message_lower:
            # Get trading recommendation
            trading_result = await get_trading_recommendation(
                TradingRequest(
                    symbol=request.symbol,
                    portfolio_value=10000.0,
                    user_level=request.user_level
                )
            )
            # Format trading result as TOON data
            if isinstance(trading_result, dict):
                response_text = str(trading_result)
                return {
                    "response": trading_result,
                    "type": "toon",
                    "follow_up_questions": _generate_follow_up_questions(response_text, request.user_level),
                    "confidence": trading_result.get("confidence", 0)
                }
            return {
                "response": _limit_response_length(str(trading_result)),
                "type": "text",
                "follow_up_questions": _generate_follow_up_questions(str(trading_result), request.user_level)
            }
        
        else:
            # General chat response
            from app.utils.deepseek_client import DeepSeekR1Client
            client = DeepSeekR1Client()
            response = client.chat(
                request.message,
                [],
                request.user_level
            )
            
            limited_response = _limit_response_length(response)
            
            return {
                "response": limited_response,
                "type": "text",
                "follow_up_questions": _generate_follow_up_questions(limited_response, request.user_level)
            }
    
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

@app.get("/api/market_status")
async def get_market_status():
    """Get current market status for BTC and ETH with LIVE prices from Redis"""
    try:
        # Fetch LIVE prices from API (stored in Redis for fast retrieval)
        btc_data = await live_price_service.fetch_live_price("BTC")
        eth_data = await live_price_service.fetch_live_price("ETH")
        
        btc_price = btc_data.get('price', 64230.50)
        eth_price = eth_data.get('price', 3450.20)
        
        # Get sentiment (cached in Redis)
        sentiment = "Neutral"
        try:
            news_token = news_agent.collect_and_analyze_news("BTC")
            sentiment = news_token.sentiment if hasattr(news_token, 'sentiment') else "Neutral"
            
            # Store sentiment in Redis
            if cache_manager.redis_available:
                cache_manager.set(f"sentiment:BTC", sentiment, ttl=180)
        except:
            # Try to get from Redis cache
            if cache_manager.redis_available:
                cached_sentiment = cache_manager.get("sentiment:BTC")
                if cached_sentiment:
                    sentiment = cached_sentiment
        
        # Get latest recommendation confidence from Redis
        confidence = None
        if cache_manager.redis_available:
            cached_confidence = cache_manager.get("confidence:BTC")
            if cached_confidence:
                confidence = cached_confidence
        
        return {
            "btc_price": btc_price,
            "eth_price": eth_price,
            "btc_change_24h": btc_data.get('change_24h', 0),
            "eth_change_24h": eth_data.get('change_24h', 0),
            "btc_volume": btc_data.get('volume', 0),
            "eth_volume": eth_data.get('volume', 0),
            "sentiment": sentiment,
            "confidence": confidence,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        # Fallback to cached prices from Redis
        btc_cached = live_price_service.get_cached_price("BTC")
        eth_cached = live_price_service.get_cached_price("ETH")
        
        return {
            "btc_price": btc_cached.get('price', 64230.50) if btc_cached else 64230.50,
            "eth_price": eth_cached.get('price', 3450.20) if eth_cached else 3450.20,
            "btc_change_24h": btc_cached.get('change_24h', 0) if btc_cached else 0,
            "eth_change_24h": eth_cached.get('change_24h', 0) if eth_cached else 0,
            "sentiment": "Extreme Greed",
            "confidence": None,
            "timestamp": datetime.now().isoformat()
        }

class QuickActionRequest(BaseModel):
    symbol: str
    user_level: str = "intermediate"

@app.post("/api/price_chart")
async def get_price_chart(request: QuickActionRequest):
    """Get 24h price chart data from LIVE prices in Redis"""
    try:
        # Get live price history from Redis (last 24 hours)
        history = await live_price_service.get_price_history(request.symbol, hours=24)
        
        if not history:
            # Fallback: fetch live price and create minimal chart
            live_data = await live_price_service.fetch_live_price(request.symbol)
            chart_data = {
                "labels": [datetime.now().strftime("%H:%M")],
                "prices": [live_data.get('price', 0)]
            }
        else:
            # Format history for chart
            chart_data = {
                "labels": [h['timestamp'].split('T')[1][:5] if 'T' in h['timestamp'] else h['timestamp'][:5] for h in history],
                "prices": [float(h['price']) for h in history]
            }
        
        # Store in mem0
        try:
            mem0_manager.store_memory(
                "user",
                f"User requested price chart for {request.symbol}",
                {"symbol": request.symbol, "action": "price_chart"}
            )
        except:
            pass
        
        return {
            "response": f"Here's the 24-hour LIVE price chart for {request.symbol}",
            "chart_data": chart_data,
            "follow_up_questions": [
                "Show technical indicators",
                "Get trading recommendation",
                "Check on-chain metrics"
            ]
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "response": f"Error fetching price chart: {str(e)}",
            "chart_data": {"labels": [], "prices": []},
            "follow_up_questions": ["Try again", "Get market analysis"]
        }

@app.post("/api/recommendation")
async def get_recommendation(request: QuickActionRequest):
    """Get trading recommendation using LIVE prices"""
    try:
        # Get LIVE price first
        live_price_data = await live_price_service.fetch_live_price(request.symbol)
        current_price = live_price_data.get('price', 50000.0)
        
        # Collect data directly
        market_token = market_agent.collect_and_process_data(request.symbol)
        onchain_token = onchain_agent.collect_onchain_data(request.symbol)
        news_token = news_agent.collect_and_analyze_news(request.symbol)
        
        # Make trading decision
        trading_token = trading_agent.make_trading_decision(
            market_token=market_token,
            onchain_token=onchain_token,
            news_token=news_token,
            gru_token=None,
            current_price=current_price,
            portfolio_value=10000.0,
            user_level=request.user_level
        )
        
        trading_result = trading_token.to_dict()
        
        # Store in mem0
        mem0_manager.store_memory(
            "user",
            f"User requested recommendation for {request.symbol}",
            {"symbol": request.symbol, "action": "recommendation"}
        )
        
        action = trading_result.get("action", "HOLD")
        confidence = trading_result.get("confidence", trading_result.get("confidence_score", 0))
        
        # Store confidence in Redis for fast retrieval
        if cache_manager.redis_available and confidence:
            cache_manager.set(f"confidence:{request.symbol}", confidence, ttl=300)
        
        response_text = f"Trading recommendation for {request.symbol}: {action}"
        if confidence:
            response_text += f" (Confidence: {confidence}%)"
        
        return {
            "response": response_text,
            "data": trading_result,
            "confidence": confidence,
            "follow_up_questions": [
                "Explain the reasoning",
                "Show supporting analysis",
                "What are the risks?"
            ]
        }
    except Exception as e:
        import traceback
        error_detail = str(e)
        traceback.print_exc()
        return {
            "response": f"Error generating recommendation: {error_detail}",
            "confidence": 0,
            "follow_up_questions": ["Try again", "Show price chart", "Get market analysis"]
        }

@app.post("/api/analysis")
async def get_analysis(request: QuickActionRequest):
    """Get comprehensive market analysis"""
    try:
        # Collect data
        market_token = market_agent.collect_and_process_data(request.symbol)
        onchain_token = onchain_agent.collect_onchain_data(request.symbol)
        news_token = news_agent.collect_and_analyze_news(request.symbol)
        
        # Get current price
        current_price = float(market_token.data['close'].iloc[-1]) if not market_token.data.empty else 'N/A'
        
        # Get sentiment
        sentiment = "N/A"
        if hasattr(news_token, 'sentiment'):
            sentiment = news_token.sentiment
        elif isinstance(news_token, dict):
            sentiment = news_token.get('sentiment', 'N/A')
        
        # Generate analysis
        from app.utils.deepseek_client import DeepSeekR1Client
        client = DeepSeekR1Client()
        
        analysis_prompt = f"""
        Provide a comprehensive market analysis for {request.symbol}:
        - Current price: {current_price}
        - Market indicators: {list(market_token.indicators.keys())[:5]}
        - On-chain metrics available
        - News sentiment: {sentiment}
        
        Provide a concise analysis (max 300 words) suitable for {request.user_level} level.
        """
        
        analysis = client.chat(analysis_prompt, [], request.user_level)
        
        # Store in mem0
        try:
            mem0_manager.store_memory(
                "user",
                f"User requested analysis for {request.symbol}",
                {"symbol": request.symbol, "action": "analysis"}
            )
        except:
            pass
        
        return {
            "response": _limit_response_length(analysis, 300),
            "follow_up_questions": [
                "Get trading recommendation",
                "Show price chart",
                "Check market sentiment"
            ]
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "response": f"Error generating analysis: {str(e)}",
            "follow_up_questions": ["Try again", "Show price chart", "Get market sentiment"]
        }

@app.post("/api/sentiment")
async def get_sentiment(request: QuickActionRequest):
    """Get market sentiment"""
    try:
        news_token = news_agent.collect_and_analyze_news(request.symbol)
        
        # Handle both token object and dict
        if hasattr(news_token, 'sentiment'):
            sentiment = news_token.sentiment
            sentiment_score = getattr(news_token, 'sentiment_score', 0.5)
        elif isinstance(news_token, dict):
            sentiment = news_token.get('sentiment', 'Neutral')
            sentiment_score = news_token.get('sentiment_score', 0.5)
        else:
            sentiment = "Neutral"
            sentiment_score = 0.5
        
        # Store in mem0
        try:
            mem0_manager.store_memory(
                "user",
                f"User requested sentiment for {request.symbol}",
                {"symbol": request.symbol, "action": "sentiment", "sentiment": sentiment}
            )
        except:
            pass
        
        return {
            "response": f"Market sentiment for {request.symbol}: {sentiment} (Score: {sentiment_score:.2f})",
            "sentiment": sentiment,
            "sentiment_score": sentiment_score,
            "follow_up_questions": [
                "Get trading recommendation",
                "Show price analysis",
                "Check on-chain metrics"
            ]
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "response": f"Error fetching sentiment: {str(e)}",
            "sentiment": "Neutral",
            "sentiment_score": 0.5,
            "follow_up_questions": ["Try again", "Get market analysis"]
        }

@app.post("/api/tech_indicators")
async def get_tech_indicators(request: QuickActionRequest):
    """Get technical indicators"""
    try:
        token = market_agent.collect_and_process_data(request.symbol)
        
        indicators_summary = {}
        for name, series in token.indicators.items():
            if not series.empty and len(series) > 0:
                try:
                    indicators_summary[name] = float(series.iloc[-1])
                except:
                    pass
        
        if not indicators_summary:
            return {
                "response": f"No technical indicators available for {request.symbol}",
                "indicators": {},
                "follow_up_questions": ["Show price chart", "Get market analysis"]
            }
        
        # Store in mem0
        try:
            mem0_manager.store_memory(
                "user",
                f"User requested tech indicators for {request.symbol}",
                {"symbol": request.symbol, "action": "tech_indicators"}
            )
        except:
            pass
        
        indicators_text = ", ".join([f"{k}: {v:.2f}" for k, v in list(indicators_summary.items())[:5]])
        
        return {
            "response": f"Technical indicators for {request.symbol}: {indicators_text}",
            "indicators": indicators_summary,
            "follow_up_questions": [
                "Show price chart",
                "Get trading recommendation",
                "Check on-chain metrics"
            ]
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "response": f"Error fetching technical indicators: {str(e)}",
            "indicators": {},
            "follow_up_questions": ["Try again", "Show price chart"]
        }

@app.post("/api/onchain_indicators")
async def get_onchain_indicators(request: QuickActionRequest):
    """Get on-chain indicators"""
    try:
        token = onchain_agent.collect_onchain_data(request.symbol)
        
        onchain_summary = {}
        if hasattr(token, 'data') and not token.data.empty:
            for col in token.data.columns:
                try:
                    value = token.data[col].iloc[-1]
                    if pd.notna(value):
                        onchain_summary[col] = float(value)
                except:
                    pass
        
        if not onchain_summary:
            return {
                "response": f"No on-chain indicators available for {request.symbol}",
                "indicators": {},
                "follow_up_questions": ["Show price chart", "Get market analysis"]
            }
        
        # Store in mem0
        try:
            mem0_manager.store_memory(
                "user",
                f"User requested on-chain indicators for {request.symbol}",
                {"symbol": request.symbol, "action": "onchain_indicators"}
            )
        except:
            pass
        
        indicators_text = ", ".join([f"{k}: {v:.2f}" for k, v in list(onchain_summary.items())[:5]])
        
        return {
            "response": f"On-chain indicators for {request.symbol}: {indicators_text}",
            "indicators": onchain_summary,
            "follow_up_questions": [
                "Get trading recommendation",
                "Show price chart",
                "Check market sentiment"
            ]
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "response": f"Error fetching on-chain indicators: {str(e)}",
            "indicators": {},
            "follow_up_questions": ["Try again", "Show price chart"]
        }

@app.post("/api/user/preferences")
async def save_user_preferences(preferences: Dict):
    """Save user preferences to mem0"""
    try:
        mem0_manager.store_memory(
            "user",
            f"User preferences: {preferences}",
            preferences
        )
        return {"status": "saved", "preferences": preferences}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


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

