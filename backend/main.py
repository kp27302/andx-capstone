"""FastAPI application entry point"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List, Dict
from datetime import datetime
import asyncio
import os
import json
from app.agents.market_agent import MarketAgent
from app.agents.onchain_agent import OnChainAgent
from app.agents.news_agent import NewsAgent
# from app.agents.gru_training_agent import GRUTrainingAgent
from app.agents.trading_agent import TradingAgent
# from app.agents.reflection_agent import ReflectionAgent
from app.services.learn_chat_mode import LearnChatMode
from app.utils.task_queue import TaskQueue
from app.utils.monitoring import monitor

from app.utils.mem0_manager import Mem0Manager
from app.services.market_data_service import market_data_service as live_price_service
from app.utils.caching import cache_manager
from app.config.data_config import DataConfig
from app.api.price_endpoints import router as price_router
from contextlib import asynccontextmanager
import pandas as pd
import numpy as np
import asyncio

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events"""
    # Startup
    print("Starting ANDX Intelligence Layer...")
    
    # Start continuous live price updates for BTC and ETH
    task = asyncio.create_task(
        live_price_service.update_live_prices_continuously(
            symbols=["BTC", "ETH"],
            interval=60  # Update every 60 seconds
        )
    )
    print("Live price update service started (updates every 60s)")
    
    yield
    
    # Shutdown
    print("Shutting down...")
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    print("Shutdown complete")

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

# Include price endpoints for frontend/chat UI
app.include_router(price_router)

# Include XP endpoints
from app.api.xp_endpoints import router as xp_router
app.include_router(xp_router)

# Request models
class ChatRequest(BaseModel):
    message: str
    user_level: str = "intermediate"
    symbol: Optional[str] = "BTC"
    agent_type: Optional[str] = "general_chat"  # market_agent, news_agent, onchain_agent, trading_agent, learn_agent, general_chat
    user_id: Optional[str] = None  # For conversation tracking


class FlashcardRequest(BaseModel):
    topic: str
    user_level: str = "intermediate"
    count: int = 5
    user_id: Optional[str] = None


class QuizRequest(BaseModel):
    topic: str
    user_level: str = "intermediate"
    question_count: int = 3
    user_id: Optional[str] = None


class QuizSubmitRequest(BaseModel):
    quiz_data: Dict
    answers: Dict[int, str]
    user_id: Optional[str] = None


class BacktestRequest(BaseModel):
    asset: str = "BTC"  # BTC or ETH
    timeframe: str = "24h"  # 8h or 24h
    days: int = 7  # 1-30 days of data

class TradingRequest(BaseModel):
    symbol: str
    portfolio_value: float
    user_level: str = "intermediate"

# Initialize agents
market_agent = MarketAgent()
onchain_agent = OnChainAgent()
news_agent = NewsAgent()
# gru_training_agent = GRUTrainingAgent()
trading_agent = TradingAgent()
# reflection_agent = ReflectionAgent()
learn_chat_mode = LearnChatMode()
task_queue = TaskQueue()

mem0_manager = Mem0Manager()

# Conversation history storage (in-memory)
# Key: user_id, Value: List of {"role": "user"/"assistant", "content": "...", "timestamp": "..."}
conversation_history: Dict[str, List[Dict]] = {}
MAX_CONVERSATION_HISTORY = 10  # Keep last 10 messages per user

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "ANDX Intelligence Layer API",
        "version": "0.1.0",
        "status": "running",
        "frontend_url": "http://localhost:3000",
        "docs_url": "http://localhost:8000/docs"
    }

@app.get("/health")
async def health_check():
    """System health check"""
    health = monitor.health_check()
    return health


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

def _get_conversation_context(user_id: str, limit: int = 5) -> List[Dict]:
    """Get recent conversation history for a user"""
    if user_id not in conversation_history:
        return []
    history = conversation_history[user_id]
    return history[-limit:] if len(history) > limit else history

def _add_to_conversation_history(user_id: str, role: str, content: str):
    """Add message to conversation history"""
    if user_id not in conversation_history:
        conversation_history[user_id] = []
    
    conversation_history[user_id].append({
        "role": role,
        "content": content,
        "timestamp": datetime.now().isoformat()
    })
    
    # Keep only last MAX_CONVERSATION_HISTORY messages
    if len(conversation_history[user_id]) > MAX_CONVERSATION_HISTORY:
        conversation_history[user_id] = conversation_history[user_id][-MAX_CONVERSATION_HISTORY:]

def _extract_symbol_from_message(message: str) -> Optional[str]:
    """Extract cryptocurrency symbol from user message"""
    message_upper = message.upper()
    
    # Check for common symbol patterns
    if ' ETH ' in message_upper or message_upper.startswith('ETH ') or message_upper.endswith(' ETH') or 'ETHEREUM' in message_upper:
        return "ETH"
    elif ' BTC ' in message_upper or message_upper.startswith('BTC ') or message_upper.endswith(' BTC') or 'BITCOIN' in message_upper:
        return "BTC"
    elif ' BNB ' in message_upper or message_upper.startswith('BNB ') or 'BINANCE' in message_upper:
        return "BNB"
    elif ' SOL ' in message_upper or message_upper.startswith('SOL ') or 'SOLANA' in message_upper:
        return "SOL"
    elif ' ADA ' in message_upper or message_upper.startswith('ADA ') or 'CARDANO' in message_upper:
        return "ADA"
    elif ' XRP ' in message_upper or message_upper.startswith('XRP '):
        return "XRP"
    elif ' DOGE ' in message_upper or message_upper.startswith('DOGE ') or 'DOGECOIN' in message_upper:
        return "DOGE"
    
    return None

def _format_context_for_agent(memories: List[Dict], conversation_history: List[Dict]) -> str:
    """Format memories and conversation history into context string for agent"""
    context_parts = []
    
    # Format mem0 memories
    if memories:
        context_parts.append("Relevant Context from Previous Conversations:")
        for i, memory in enumerate(memories[:5], 1):
            memory_text = memory.get('memory', '') or memory.get('content', '')
            if memory_text:
                context_parts.append(f"  {i}. {memory_text}")
    
    # Format conversation history
    if conversation_history:
        context_parts.append("\nRecent Conversation History:")
        for msg in conversation_history[-5:]:  # Last 5 messages
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            if content:
                context_parts.append(f"  {role.capitalize()}: {content[:200]}...")  # Truncate long messages
    
    return "\n".join(context_parts) if context_parts else ""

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
    
    # If no context-specific questions generated, add defaults
    if not questions:
        questions.extend([
            "Tell me about Bitcoin",
            "What's the latest crypto news?",
            "Explain crypto basics"
        ])
        
    return questions[:3]  # Return top 3

@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Chat endpoint with agent selection and XP tracking (Streaming)"""
    
    async def event_generator():
        try:
            # Yield initial status
            yield f"data: {json.dumps({'type': 'status', 'content': 'Initializing agent...'})}\n\n"
            
            from app.services.xp_service import XPService
            
            # Determine user_id for conversation tracking
            user_id = request.user_id or request.user_level
            
            # Initialize XP service
            xp_service = XPService(user_id=user_id)
            
            # Yield status
            yield f"data: {json.dumps({'type': 'status', 'content': 'Retrieving context...'})}\n\n"
            
            # Retrieve memories and conversation history for context
            memories = []
            conversation_hist = []
            context_str = ""
            
            try:
                memories = mem0_manager.retrieve_memory("user", request.message, limit=5)
                conversation_hist = _get_conversation_context(user_id, limit=5)
                context_str = _format_context_for_agent(memories, conversation_hist)
            except Exception as e:
                print(f"WARNING: Error retrieving context: {e}")
            
            # Add user message to conversation history
            _add_to_conversation_history(user_id, "user", request.message)
            
            # Determine agent type first
            agent_type = request.agent_type or "general_chat"
            
            # Yield status
            yield f"data: {json.dumps({'type': 'status', 'content': f'Consulting {agent_type.replace("_", " ")}...'})}\n\n"
            
            # Extract symbol from message if not provided
            detected_symbol = _extract_symbol_from_message(request.message)
            symbol = request.symbol or detected_symbol
            
            # If no symbol is provided or detected, ask user to specify (for agent types that need symbols)
            if not symbol and agent_type in ["market_agent", "news_agent", "onchain_agent", "trading_agent"]:
                response_text = f"I'd be happy to help with {agent_type.replace('_', ' ')} analysis! However, I need to know which cryptocurrency you'd like me to analyze. Please specify a symbol like BTC, ETH, BNB, SOL, ADA, XRP, or DOGE.\n\nFor example: \"Latest sentiment about ETH\" or \"Market analysis for BTC\""
                response_type = "text"
                new_knowledge = False
                task_completed = False
                
                # Add assistant response to conversation history
                _add_to_conversation_history(user_id, "assistant", response_text)
                
                # Track XP (minimal for clarification request)
                xp_result = xp_service.add_xp(
                    agent_type=agent_type,
                    question=request.message,
                    new_knowledge=False,
                    task_completed=False
                )
                
                result = {
                    "response": response_text,
                    "type": response_type,
                    "follow_up_questions": [
                        "Analyze BTC",
                        "Analyze ETH",
                        "What symbols do you support?"
                    ],
                    "xp": xp_result,
                    "progress": xp_service.get_progress()
                }
                yield f"data: {json.dumps({'type': 'result', 'data': result})}\n\n"
                return
            
            # Initialize response variables
            response_text = ""
            response_type = "text"
            confidence = None
            new_knowledge = False
            task_completed = False
            
            # Route to selected agent with CrewAI chat interface
            if agent_type == "market_agent":
                # Market Agent - use chat interface with CrewAI Task
                try:
                    response_text = await asyncio.to_thread(
                        market_agent.chat,
                        user_message=request.message,
                        context=context_str,
                        symbol=symbol,
                        user_level=request.user_level,
                        user_id=user_id
                    )
                    new_knowledge = True
                except Exception as e:
                    print(f"WARNING: Error in market agent chat, falling back to direct method: {e}")
                    # Fallback to original method if chat fails
                    market_token = await asyncio.to_thread(
                        market_agent.collect_and_process_data,
                        symbol=symbol,
                        start_date=DataConfig.DATA_START_DATE,
                        end_date=DataConfig.DATA_END_DATE
                    )
                    if hasattr(market_token, 'analytical_insights') and market_token.analytical_insights:
                        insights = market_token.analytical_insights
                        current_price = market_token.data['close'].iloc[-1]
                        price_change = ((market_token.data['close'].iloc[-1] - market_token.data['close'].iloc[-2]) / market_token.data['close'].iloc[-2] * 100) if len(market_token.data) > 1 else 0
                        response_text = f"Market Analysis for {symbol}: Price ${current_price:,.2f} ({price_change:+.2f}%). {request.message}"
                    else:
                        response_text = f"Market data collected for {symbol}. {request.message}"
                    new_knowledge = True
            
            elif agent_type == "news_agent":
                # News Agent - use chat interface with CrewAI Task
                try:
                    response_text = await asyncio.to_thread(
                        news_agent.chat,
                        user_message=request.message,
                        context=context_str,
                        symbol=symbol,
                        user_level=request.user_level,
                        user_id=user_id
                    )
                    new_knowledge = True
                except Exception as e:
                    print(f"WARNING: Error in news agent chat, falling back to direct method: {e}")
                    # Fallback to original method if chat fails
                    try:
                        news_token = await asyncio.to_thread(
                            news_agent.collect_and_analyze_news,
                            symbol=symbol,
                            limit=20
                        )
                        symbol_articles = getattr(news_token, 'articles', [])
                        if symbol_articles:
                            response_text = f"News Analysis for {symbol}: Found {len(symbol_articles)} articles. {request.message}"
                        else:
                            response_text = f"Collecting news for {symbol}. {request.message}"
                    except Exception as e2:
                        print(f"WARNING: Error in news agent fallback: {e2}")
                        response_text = f"News analysis for {symbol}. {request.message}"
                    new_knowledge = True
            
            elif agent_type == "onchain_agent":
                # On-Chain Agent - use chat interface with CrewAI Task
                try:
                    response_text = await asyncio.to_thread(
                        onchain_agent.chat,
                        user_message=request.message,
                        context=context_str,
                        symbol=symbol,
                        user_level=request.user_level,
                        user_id=user_id
                    )
                    new_knowledge = True
                except Exception as e:
                    print(f"WARNING: Error in onchain agent chat, falling back to direct method: {e}")
                    # Fallback to original method if chat fails
                    # Fallback to original method if chat fails
                    # Optimize: Use shorter timeframe for faster response (last 90 days sufficient for stored models)
                    from datetime import timedelta
                    start_date_opt = (datetime.now() - timedelta(days=90)).strftime('%Y-%m-%d')
                    
                    onchain_token = await asyncio.to_thread(
                        onchain_agent.collect_onchain_data,
                        symbol=symbol,
                        start_date=start_date_opt,
                        end_date=DataConfig.DATA_END_DATE
                    )
                    insights = getattr(onchain_token, 'analytical_insights', {})
                    regime = insights.get('onchain_regime', 'unknown') if insights else 'unknown'
                    response_text = f"On-Chain Analysis for {symbol}: Regime {regime}. {request.message}"
                    new_knowledge = True
            
            elif agent_type == "trading_agent":
                # Trading Agent - use chat interface with CrewAI Task
                try:
                    response_text = await asyncio.to_thread(
                        trading_agent.chat,
                        user_message=request.message,
                        context=context_str,
                        symbol=symbol,
                        user_level=request.user_level,
                        user_id=user_id
                    )
                    new_knowledge = True
                    # If user asks for recommendation, also get the structured recommendation
                    if "recommend" in request.message.lower() or "trade" in request.message.lower() or "buy" in request.message.lower() or "sell" in request.message.lower():
                        try:
                            trading_result = await get_trading_recommendation(
                                TradingRequest(
                                    symbol=symbol,
                                    portfolio_value=10000.0,
                                    user_level=request.user_level
                                )
                            )
                            if isinstance(trading_result, dict):
                                # Append structured recommendation to chat response
                                action = trading_result.get("action", "HOLD")
                                conf = trading_result.get("confidence", 0)
                                response_text += f"\n\nTrading Recommendation: {action} (Confidence: {conf}%)"
                                response_type = "toon"
                                confidence = conf
                                task_completed = True
                        except Exception as e:
                            print(f"WARNING: Error getting trading recommendation: {e}")
                except Exception as e:
                    print(f"WARNING: Error in trading agent chat, falling back to direct method: {e}")
                    # Fallback to original method if chat fails
                    try:
                        trading_result = await get_trading_recommendation(
                            TradingRequest(
                                symbol=symbol,
                                portfolio_value=10000.0,
                                user_level=request.user_level
                            )
                        )
                        if isinstance(trading_result, dict):
                            response_text = str(trading_result)
                            response_type = "toon"
                            confidence = trading_result.get("confidence", 0)
                            task_completed = True
                        else:
                            response_text = str(trading_result)
                    except Exception as e2:
                        print(f"WARNING: Error in trading agent fallback: {e2}")
                        response_text = f"Trading analysis for {symbol}. {request.message}"
            
            elif agent_type == "learn_agent":
                # Learn + Chat Agent - educational content
                try:
                    response_text = await asyncio.to_thread(
                        learn_chat_mode.chat,
                        user_message=request.message,
                        context=context_str,
                        symbol=symbol,
                        user_level=request.user_level,
                        user_id=user_id
                    )
                    new_knowledge = True
                except Exception as e:
                    print(f"WARNING: Error in learn agent chat: {e}")
                    response_text = f"Let's learn about crypto! {request.message}"
            
            else:
                # General Chat - use Llama chat utility
                from app.utils.chat_utility import get_chat_utility
                chat_util = get_chat_utility()
                response_text = await asyncio.to_thread(chat_util.simple_chat, request.message)
            
            # Yield status
            yield f"data: {json.dumps({'type': 'status', 'content': 'Finalizing response...'})}\n\n"
            
            # Add assistant response to conversation history
            _add_to_conversation_history(user_id, "assistant", response_text)
            
            # Store full conversation context in mem0
            try:
                mem0_manager.store_memory(
                    "user",
                    f"User asked: {request.message}\nAgent ({agent_type}) responded: {response_text[:200]}...",
                    {
                        "user_level": request.user_level,
                        "symbol": symbol,
                        "agent_type": agent_type,
                        "user_id": user_id
                    }
                )
            except Exception as e:
                print(f"WARNING: Error storing memory: {e}")
            
            # Track XP
            xp_result = xp_service.add_xp(
                agent_type=agent_type,
                question=request.message,
                new_knowledge=new_knowledge,
                task_completed=task_completed
            )
            
            # Parse response for structured data (citations, etc.)
            parsed_response = _parse_agent_response(response_text)
            final_response_text = parsed_response["text"]
            citations = parsed_response.get("citations", [])
            
            # Limit response length
            limited_response = _limit_response_length(final_response_text)
            
            # Get progress for response
            progress = xp_service.get_progress()
            
            result = {
                "response": limited_response if response_type == "text" else final_response_text,
                "type": response_type,
                "follow_up_questions": _generate_follow_up_questions(limited_response, request.user_level),
                "xp": xp_result,
                "progress": progress
            }
            
            if citations:
                result["citations"] = citations
                
            if confidence is not None:
                result["confidence"] = confidence
            
            # Yield final result
            yield f"data: {json.dumps({'type': 'result', 'data': result})}\n\n"
            
        except Exception as e:
            print(f"Error in chat stream: {e}")
            error_result = {
                "response": f"I encountered an error: {str(e)}",
                "type": "text",
                "follow_up_questions": [],
                "xp": {"xp_gained": 0, "reason": "Error"},
                "progress": {}
            }
            yield f"data: {json.dumps({'type': 'result', 'data': error_result})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

def _parse_agent_response(text: str) -> Dict:
    """Parse agent response to extract structured data like citations"""
    result = {"text": text, "citations": []}
    
    # Check for SOURCES & ANALYSIS block
    if "SOURCES & ANALYSIS" in text:
        parts = text.split("SOURCES & ANALYSIS")
        main_text = parts[0].strip()
        data_block = parts[1]
        
        citations = []
        current_citation = None
        
        # Parse lines like: - Title... | S:0.50 N:8.0 L:9.0 Sp:1.0
        # And: Link: http://...
        import re
        for line in data_block.split('\n'):
            line = line.strip()
            if line.startswith('- '):
                try:
                    # Extract title and scores
                    if '|' in line:
                        title_part, scores_part = line.split('|', 1)
                        title = title_part[2:].strip() # Remove "- "
                        
                        # Parse scores
                        sentiment_match = re.search(r'S:(-?\d+\.\d+)', scores_part)
                        novelty_match = re.search(r'N:(\d+\.?\d*)', scores_part)
                        latest_match = re.search(r'L:(\d+\.?\d*)', scores_part)
                        spam_match = re.search(r'Sp:(\d+\.?\d*)', scores_part)
                        
                        current_citation = {
                            "title": title,
                            "url": f"https://www.google.com/search?q={title.replace(' ', '+')}", # Default valid URL
                            "scores": {
                                "novelty": float(novelty_match.group(1)) if novelty_match else 0,
                                "latest": float(latest_match.group(1)) if latest_match else 0,
                                "spam": float(spam_match.group(1)) if spam_match else 0
                            },
                            "sentiment": {
                                "score": float(sentiment_match.group(1)) if sentiment_match else 0,
                                "label": "Neutral" # Derived in frontend
                            }
                        }
                        citations.append(current_citation)
                except Exception as e:
                    print(f"Error parsing citation line: {line} - {e}")
            
            elif line.startswith('Link:') and current_citation:
                try:
                    url = line.split('Link:', 1)[1].strip()
                    if url and url != '#' and url.startswith('http'):
                        current_citation['url'] = url
                except:
                    pass
        
        result["text"] = main_text
        result["citations"] = citations
        
    return result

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


from fastapi import BackgroundTasks

async def update_sentiment_cache(symbol: str):
    """Background task to update sentiment cache"""
    try:
        news_token = await asyncio.to_thread(news_agent.collect_and_analyze_news, symbol)
        sentiment = news_token.sentiment if hasattr(news_token, 'sentiment') else "Neutral"
        if cache_manager.redis_available:
            cache_manager.set(f"sentiment:{symbol}", sentiment, ttl=300) # 5 min TTL
    except Exception as e:
        print(f"Error updating sentiment cache: {e}")

@app.get("/api/market_status")
async def get_market_status(background_tasks: BackgroundTasks):
    """Get current market status for BTC and ETH with LIVE prices from Redis"""
    try:
        # Fetch LIVE prices from API (stored in Redis for fast retrieval)
        btc_data = await live_price_service.fetch_live_price("BTC")
        eth_data = await live_price_service.fetch_live_price("ETH")
        
        btc_price = btc_data.get('price', 64230.50)
        eth_price = eth_data.get('price', 3450.20)
        
        # Get sentiment (cached in Redis)
        sentiment = "Neutral"
        if cache_manager.redis_available:
            cached_sentiment = cache_manager.get("sentiment:BTC")
            if cached_sentiment:
                sentiment = cached_sentiment
            else:
                # Trigger background update if cache missing
                background_tasks.add_task(update_sentiment_cache, "BTC")
        else:
             # Fallback if no Redis: trigger background update anyway (though cache won't work well without it)
             # For now, just return Neutral to avoid blocking
             background_tasks.add_task(update_sentiment_cache, "BTC")
        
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
        
        # Generate analysis - use Llama chat utility for general chat
        from app.utils.chat_utility import get_chat_utility
        chat_util = get_chat_utility()
        
        analysis_prompt = f"""
        Provide a comprehensive market analysis for {request.symbol}:
        - Current price: {current_price}
        - Market indicators: {list(market_token.indicators.keys())[:5]}
        - On-chain metrics available
        - News sentiment: {sentiment}
        
        Provide a concise analysis (max 300 words) suitable for {request.user_level} level.
        """
        
        analysis = chat_util.simple_chat(analysis_prompt)
        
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

@app.get("/api/agent-data/{symbol}")
async def get_agent_data(symbol: str, agent: Optional[str] = None, hours: float = 6.0):
    """Get agent data from Redis (past 6 hours by default)"""
    try:
        from app.utils.agent_data_store import get_agent_data_store
        data_store = get_agent_data_store()
        
        if agent:
            # Get specific agent data
            data = data_store.get_agent_data(agent, symbol, hours=hours)
            return {
                "symbol": symbol,
                "agent": agent,
                "hours": hours,
                "count": len(data),
                "data": data
            }
        else:
            # Get all agents data
            all_data = data_store.get_all_agents_data(symbol, hours=hours)
            summary = data_store.get_data_summary(symbol, hours=hours)
            return {
                "symbol": symbol,
                "hours": hours,
                "summary": summary,
                "data": all_data
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/agent-data/{symbol}/summary")
async def get_agent_data_summary(symbol: str, hours: float = 6.0):
    """Get summary of agent data for a symbol"""
    try:
        from app.utils.agent_data_store import get_agent_data_store
        data_store = get_agent_data_store()
        summary = data_store.get_data_summary(symbol, hours=hours)
        return summary
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/agent-data/stats")
async def get_agent_data_stats():
    """Get Redis statistics for agent data storage"""
    try:
        from app.utils.agent_data_store import get_agent_data_store
        data_store = get_agent_data_store()
        stats = data_store.get_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============ Learn + Chat Endpoints ============

@app.get("/api/learn/topics")
async def get_learning_topics(user_level: str = "intermediate"):
    """Get available learning topics"""
    try:
        topics = learn_chat_agent.get_available_topics(user_level)
        return {
            "status": "success",
            "user_level": user_level,
            "topics": topics
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class LearnGenerateRequest(BaseModel):
    topic: str
    user_level: str = "intermediate"

@app.post("/api/learn/generate")
async def generate_learning_content(request: LearnGenerateRequest):
    """Generate flashcards and quiz for a topic using configured Chat LLM"""
    try:
        # Generate flashcards (5 cards)
        flashcards_result = learn_chat_agent.generate_flashcards(
            topic=request.topic,
            user_level=request.user_level,
            count=5
        )
        
        # Generate quiz (5 questions)
        quiz_result = learn_chat_agent.generate_quiz(
            topic=request.topic,
            user_level=request.user_level,
            question_count=5
        )
        
        # Extract data from results
        flashcards = flashcards_result.get("flashcards", []) if isinstance(flashcards_result, dict) else []
        quiz = quiz_result.get("questions", []) if isinstance(quiz_result, dict) else []
        
        return {
            "topic": request.topic,
            "flashcards": flashcards,
            "quiz": quiz
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/learn/complete")
async def complete_learning(topic: str = "", flashcards_viewed: int = 0, quiz_score: float = 0, user_id: str = "default"):
    """Mark learning session complete and award XP"""
    try:
        from app.services.xp_service import XPService
        
        xp_service = XPService(user_id=user_id)
        total_xp = 0
        
        # Award XP for flashcards viewed
        if flashcards_viewed > 0:
            flashcard_result = xp_service.add_flashcard_xp(count=flashcards_viewed, topic=topic)
            total_xp += flashcard_result.get("xp_gained", 0)
        
        # Award XP for quiz based on score
        if quiz_score > 0:
            quiz_result = xp_service.add_quiz_xp(score_percent=quiz_score, topic=topic)
            total_xp += quiz_result.get("xp_gained", 0)
        
        return {
            "status": "success",
            "total_xp_gained": total_xp,
            "progress": xp_service.get_progress()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/learn/flashcards")
async def generate_flashcards(request: FlashcardRequest):
    """Generate flashcards for a topic"""
    try:
        from app.services.xp_service import XPService
        
        user_id = request.user_id or "default"
        flashcards = learn_chat_agent.generate_flashcards(
            topic=request.topic,
            user_level=request.user_level,
            count=request.count
        )
        
        return flashcards
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/learn/flashcards/complete")
async def complete_flashcards(topic: str, count: int = 1, user_id: str = "default"):
    """Mark flashcards as viewed and award XP"""
    try:
        from app.services.xp_service import XPService
        
        xp_service = XPService(user_id=user_id)
        xp_result = xp_service.add_flashcard_xp(count=count, topic=topic)
        
        return {
            "status": "success",
            "xp_result": xp_result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/learn/quiz")
async def generate_quiz(request: QuizRequest):
    """Generate a quiz for a topic"""
    try:
        quiz = learn_chat_agent.generate_quiz(
            topic=request.topic,
            user_level=request.user_level,
            question_count=request.question_count
        )
        
        return quiz
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/learn/quiz/submit")
async def submit_quiz(request: QuizSubmitRequest):
    """Submit quiz answers and get results with XP"""
    try:
        from app.services.xp_service import XPService
        
        user_id = request.user_id or "default"
        
        # Grade the quiz
        results = learn_chat_agent.grade_quiz(
            quiz_id="",
            answers=request.answers,
            quiz_data=request.quiz_data
        )
        
        # Award XP based on results
        xp_service = XPService(user_id=user_id)
        
        # Calculate difficulty breakdown
        difficulty_breakdown = {"easy": 0, "medium": 0, "hard": 0}
        for r in results.get("results", []):
            if r.get("is_correct"):
                # Find difficulty from quiz data
                for q in request.quiz_data.get("questions", []):
                    if q.get("id") == r.get("question_id"):
                        diff = q.get("difficulty", "medium")
                        difficulty_breakdown[diff] = difficulty_breakdown.get(diff, 0) + 1
                        break
        
        xp_result = xp_service.add_quiz_xp(
            score_percent=results.get("score_percent", 0),
            difficulty_breakdown=difficulty_breakdown,
            topic=request.quiz_data.get("topic")
        )
        
        results["xp_result"] = xp_result
        
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/learn/progress")
async def get_learning_progress(user_id: str = "default"):
    """Get user's learning progress"""
    try:
        progress = learn_chat_agent.get_learning_progress(user_id)
        return {
            "status": "success",
            "progress": progress
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============ Backtest Endpoints ============

@app.post("/api/backtest")
async def run_backtest(request: BacktestRequest):
    """Run backtest for BTC or ETH with live data"""
    try:
        from app.tools.backtest_tool import backtest_btc, backtest_eth, backtest_both_assets
        import json
        
        if request.asset.upper() == "BTC":
            result = backtest_btc(timeframe=request.timeframe, days=request.days)
        elif request.asset.upper() == "ETH":
            result = backtest_eth(timeframe=request.timeframe, days=request.days)
        elif request.asset.upper() == "BOTH":
            result = backtest_both_assets(timeframe=request.timeframe, days=request.days)
        else:
            raise HTTPException(status_code=400, detail="Asset must be BTC, ETH, or BOTH")
        
        return json.loads(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/backtest/signal")
async def get_backtest_signal(asset: str = "BTC", timeframe: str = "24h"):
    """Get trading signal based on backtest results"""
    try:
        from app.tools.backtest_tool import get_trading_signal
        import json
        
        result = get_trading_signal(asset=asset, timeframe=timeframe)
        return json.loads(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============ Strategy Endpoints ============

@app.get("/api/strategies")
async def list_strategies():
    """List all available trading strategies"""
    try:
        from app.strategies import get_strategy_selector
        selector = get_strategy_selector()
        strategies = selector.list_strategies()
        return {
            "status": "success",
            "strategies": strategies
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/strategies/recommend")
async def recommend_strategy(symbol: str = "BTC", risk_tolerance: str = "medium"):
    """Get strategy recommendation for current market conditions"""
    try:
        from app.models.trading_strategies import get_strategy_selector
        
        # Get market data
        token = market_agent.collect_and_process_data(symbol)
        
        selector = get_strategy_selector()
        result = selector.select_strategy(
            price_data=token.data,
            indicators=token.indicators,
            user_risk_tolerance=risk_tolerance
        )
        
        return {
            "status": "success",
            "symbol": symbol,
            "recommendation": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/strategies/signals")
async def get_all_strategy_signals(symbol: str = "BTC"):
    """Get signals from all strategies for comparison"""
    try:
        from app.models.trading_strategies import get_strategy_selector
        
        # Get market data
        token = market_agent.collect_and_process_data(symbol)
        
        selector = get_strategy_selector()
        result = selector.get_all_signals(
            price_data=token.data,
            indicators=token.indicators
        )
        
        return {
            "status": "success",
            "symbol": symbol,
            "result": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============ On-Chain Metrics Endpoints ============

@app.get("/api/onchain/metrics")
async def get_onchain_metrics(asset: str = "BTC"):
    """Get real on-chain metrics from Ankr RPC"""
    try:
        from app.utils.data_clients import get_ankr_client
        
        ankr = get_ankr_client()
        
        if asset.upper() == "BTC":
            metrics = ankr.get_btc_onchain_metrics()
        elif asset.upper() == "ETH":
            metrics = ankr.get_eth_onchain_metrics()
        elif asset.upper() == "BOTH":
            metrics = ankr.get_all_onchain_metrics()
        else:
            raise HTTPException(status_code=400, detail="Asset must be BTC, ETH, or BOTH")
        
        return {
            "status": "success",
            "asset": asset.upper(),
            "metrics": metrics
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

