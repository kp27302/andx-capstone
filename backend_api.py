"""
Backend API for Crypto Market Agent Frontend
FastAPI backend that serves the MarketAgent to the Next.js frontend
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
import json
import asyncio
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import sys
import os
from datetime import datetime, timedelta
from typing import Optional

# Add backend to path
sys.path.append(os.path.join(os.getcwd(), 'backend'))

# Set environment variables
os.environ['LIVECOINWATCH_API_KEY'] = 'e062a3c5-41c3-43f5-9cd5-ba1c5e2fc102'
os.environ['USE_LOCAL_LLM'] = 'true'
os.environ['AGENT_LLM_MODEL'] = 'deepseek-r1-8b'
os.environ['CHAT_LLM_MODEL'] = 'deepseek-r1-8b'
os.environ['USE_MODEL_DAEMON'] = 'true'
os.environ['MEM0_API_KEY'] = 'm0-oGCuKB2ddCoPfAWo5QvjMJ2TUU8E7egn1tYR43Sd'
os.environ['HF_HOME'] = '/home/ubuntu/.cache/huggingface'
os.environ['OPENAI_BASE_URL'] = 'http://localhost:8001/v1'
os.environ['OPENAI_API_KEY'] = 'EMPTY'

from app.agents.market_agent import MarketAgent
from app.agents.news_agent import NewsAgent
from app.agents.onchain_agent import OnChainAgent
from app.agents.trading_agent import TradingAgent

app = FastAPI(title="Crypto Market Agent API", version="1.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Next.js default port
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize agents
agent = None
news_agent = None
onchain_agent = None
trading_agent = None
try:
    agent = MarketAgent()
    print("✅ MarketAgent initialized successfully!")
    news_agent = NewsAgent()
    print("✅ NewsAgent initialized successfully!")
    agent = MarketAgent()
    print("✅ MarketAgent initialized successfully!")
    news_agent = NewsAgent()
    print("✅ NewsAgent initialized successfully!")
    onchain_agent = OnChainAgent()
    print("✅ OnChainAgent initialized successfully!")
    trading_agent = TradingAgent()
    print("✅ TradingAgent initialized successfully!")
except Exception as e:
    print(f"⚠️  Error initializing Agents: {e}")
    import traceback
    traceback.print_exc()

class ChatMessage(BaseModel):
    message: str
    symbol: str = "BTC"
    agent_type: str = "market"
    user_level: str = "Intermediate"

class MarketDataRequest(BaseModel):
    symbol: str = "BTC"
    days: int = 30

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "agent_initialized": agent is not None}

@app.get("/api/live-price")
async def get_live_price(symbol: str = "BTC"):
    """Get real-time live price for a symbol"""
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        live_data = agent.get_live_price(symbol)
        if not live_data:
            raise HTTPException(status_code=500, detail="Failed to fetch live price")
        return live_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/market-data")
async def get_market_data(request: MarketDataRequest):
    """Get market data with technical indicators"""
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        token = agent.collect_and_process_data(
            symbol=request.symbol,
            start_date=datetime.now() - timedelta(days=request.days),
            end_date=datetime.now()
        )
        
        # Get current values
        current_rsi = float(token.indicators['rsi'].iloc[-1]) if 'rsi' in token.indicators else None
        current_macd = float(token.indicators['macd'].iloc[-1]) if 'macd' in token.indicators else None
        current_sma20 = float(token.indicators['sma_20'].iloc[-1]) if 'sma_20' in token.indicators else None
        current_sma50 = float(token.indicators['sma_50'].iloc[-1]) if 'sma_50' in token.indicators else None
        
        return {
            "symbol": token.symbol,
            "data_points": len(token.data),
            "indicators": {
                "rsi": current_rsi,
                "macd": current_macd,
                "sma_20": current_sma20,
                "sma_50": current_sma50,
            },
            "latest_price": float(token.data['close'].iloc[-1]),
            "latest_volume": float(token.data['volume'].iloc[-1])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

from app.config.agent_config import chat_llm

@app.post("/api/chat")
async def chat_with_agent(message: ChatMessage):
    """Chat with the selected agent (Streaming)"""
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    print(f"DEBUG: Received chat request: {message}")
    
    async def event_generator():
        try:
            # Define tone based on user level
            tone_instruction = ""
            if message.user_level == "Beginner":
                tone_instruction = "Tone: Educational, encouraging, and simple. Use analogies. Avoid jargon or explain it simply."
            elif message.user_level == "Expert":
                tone_instruction = "Tone: Professional, concise, and highly technical. Assume deep knowledge. Focus on advanced metrics and nuance."
            else: # Intermediate
                tone_instruction = "Tone: Balanced and informative. Use correct terminology but ensure clarity."

            # Dynamic Symbol Extraction
            # Check if user message contains common symbols and override the default
            import re
            common_symbols = ["BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "DOT", "MATIC", "LTC", "LINK"]
            message_upper = message.message.upper()
            
            extracted_symbol = message.symbol # Default to provided symbol
            
            # Check for full names
            if "BITCOIN" in message_upper: extracted_symbol = "BTC"
            elif "ETHEREUM" in message_upper: extracted_symbol = "ETH"
            elif "SOLANA" in message_upper: extracted_symbol = "SOL"
            elif "RIPPLE" in message_upper: extracted_symbol = "XRP"
            elif "CARDANO" in message_upper: extracted_symbol = "ADA"
            elif "DOGECOIN" in message_upper: extracted_symbol = "DOGE"
            
            # Check for tickers
            for sym in common_symbols:
                # Look for symbol as a standalone word
                if re.search(r'\b' + sym + r'\b', message_upper):
                    extracted_symbol = sym
                    break
            
            print(f"DEBUG: Extracted symbol '{extracted_symbol}' from message: '{message.message}'")
            target_symbol = extracted_symbol

            # Suggestion instruction
            suggestion_instruction = "\n\nFinally, provide 3 short, relevant follow-up questions for the user to ask next based on your response. Format them exactly as:\nSUGGESTIONS:\n1. [Question 1]\n2. [Question 2]\n3. [Question 3]"

            # ROUTING LOGIC
            if message.agent_type == "general":
                # Use Llama 2 for General Chat
                if not chat_llm:
                    pass 
                else:
                    system_prompt = f"You are a helpful Crypto Assistant. {tone_instruction} Answer general questions about blockchain concepts, history, security, and general market trends. Do not provide financial advice."
                    full_prompt = f"System: {system_prompt}\nUser: {message.message}{suggestion_instruction}"
                    
                    # Invoke chat_llm
                    response_obj = chat_llm.invoke(full_prompt)
                    raw_response = response_obj.content if hasattr(response_obj, 'content') else str(response_obj)
                    
                    # Parse suggestions
                    import re
                    suggestions = []
                    clean_response = raw_response
                    
                    if "SUGGESTIONS:" in raw_response:
                        parts = raw_response.split("SUGGESTIONS:")
                        clean_response = parts[0].strip()
                        suggestion_text = parts[1].strip()
                        suggestions = re.findall(r'\d+\.\s*(.*)', suggestion_text)
                        suggestions = suggestions[:3]
                    
                    result_data = {
                        "response": clean_response,
                        "suggestions": suggestions,
                        "citations": [],
                        "sentiment_data": None
                    }
                    yield f"data: {json.dumps({'type': 'result', 'data': result_data})}\n\n"
                    return

            # Prepend context based on agent type (for DeepSeek agents)
            context_prompt = f"User Level: {message.user_level}. {tone_instruction}\n"
            
            # NEWS AGENT
            if message.agent_type == "news" and news_agent:
                full_message = f"{message.message}{suggestion_instruction}"
                
                # Run blocking chat in thread
                yield f"data: {json.dumps({'type': 'status', 'content': f'🔍 Searching news for {target_symbol}...'})}\n\n"
                await asyncio.sleep(0.1)
                
                raw_response = await asyncio.to_thread(
                    news_agent.chat, 
                    full_message, 
                    symbol=target_symbol, 
                    user_level=message.user_level
                )
                
                # Yield result
                result_data = {
                    "response": raw_response,
                    "suggestions": [], # Parsed later if needed
                    "citations": [],
                    "sentiment_data": None
                }
                yield f"data: {json.dumps({'type': 'result', 'data': result_data})}\n\n"
                return

            # OTHER AGENTS (Simulated Streaming)
            elif message.agent_type == "onchain":
                if onchain_agent:
                    yield f"data: {json.dumps({'type': 'status', 'content': f'🔗 Fetching on-chain data for {target_symbol}...'})}\n\n"
                    await asyncio.sleep(0.1)
                    full_message = f"{message.message}{suggestion_instruction}"
                    # Run blocking chat in thread
                    agent_result = await asyncio.to_thread(
                        onchain_agent.chat,
                        full_message,
                        symbol=target_symbol,
                        user_level=message.user_level
                    )
                    
                    if isinstance(agent_result, dict):
                        raw_response = agent_result.get("response", "")
                        market_data = agent_result.get("data", None)
                    else:
                        raw_response = str(agent_result)
                        market_data = None
                    
                    # We'll attach the data to the result_data later (it uses market_data variable)
                else:
                    yield f"data: {json.dumps({'type': 'status', 'content': '⚠️ OnChain Agent not initialized, falling back to Market Agent...'})}\n\n"
                    await asyncio.sleep(0.1)
                    context_prompt += "Role: Onchain Agent. Focus on whale movements, network activity, transaction volume, and DeFi protocols. Use on-chain data to support your answers."
                    full_message = f"{context_prompt}\n\nUser Query: {message.message}{suggestion_instruction}"
                    raw_response = await asyncio.to_thread(agent.chat, full_message, symbol=target_symbol)
                
            elif message.agent_type == "trading":
                if trading_agent:
                    yield f"data: {json.dumps({'type': 'status', 'content': f'📈 Analyzing technical indicators for {target_symbol}...'})}\n\n"
                    await asyncio.sleep(0.1)
                    full_message = f"{message.message}{suggestion_instruction}"
                    
                    # Run blocking chat in thread
                    raw_response = await asyncio.to_thread(
                        trading_agent.chat,
                        full_message,
                        symbol=target_symbol,
                        user_level=message.user_level
                    )
                    
                    market_data = None # Trading agent incorporates data into response
                else:
                    yield f"data: {json.dumps({'type': 'status', 'content': '⚠️ Trading Agent not initialized, falling back to Market Agent...'})}\n\n"
                    await asyncio.sleep(0.1)
                    context_prompt += "Role: Trading Agent. Focus on technical analysis, risk management, entry/exit strategies, and portfolio allocation. Be objective."
                    full_message = f"{context_prompt}\n\nUser Query: {message.message}{suggestion_instruction}"
                    raw_response = await asyncio.to_thread(agent.chat, full_message, symbol=target_symbol)
                
            else: # Market (default)
                yield f"data: {json.dumps({'type': 'status', 'content': f'🤖 Processing request for {target_symbol}...'})}\n\n"
                await asyncio.sleep(0.1)
                # context_prompt is NOT added here to allow MarketAgent full control
                full_message = f"{message.message}{suggestion_instruction}"
                
                # Market Agent now returns a dict with 'response' and 'data'
                agent_result = await asyncio.to_thread(agent.chat, full_message, symbol=target_symbol, user_level=message.user_level)
                
                if isinstance(agent_result, dict):
                    raw_response = agent_result.get("response", "")
                    # We'll attach the data to the result_data later
                    market_data = agent_result.get("data", None)
                else:
                    raw_response = str(agent_result)
                    market_data = None
            
            # Process non-streaming result (for simulated agents)
            import re
            suggestions = []
            clean_response = raw_response
            
            # Handle dict response if any other agent returns dict (already handled for Market Agent above)
            if isinstance(raw_response, dict):
                clean_response = raw_response.get("response", "")
            
            if "SUGGESTIONS:" in clean_response:
                parts = clean_response.split("SUGGESTIONS:")
                clean_response = parts[0].strip()
                suggestion_text = parts[1].strip()
                suggestions = re.findall(r'\d+\.\s*(.*)', suggestion_text)
                suggestions = suggestions[:3]
            
            result_data = {
                "response": clean_response,
                "suggestions": suggestions,
                "citations": [],
                "sentiment_data": market_data if message.agent_type == "market" else None
            }
            
            # Custom JSON encoder for numpy types
            class NumpyEncoder(json.JSONEncoder):
                def default(self, obj):
                    if isinstance(obj, (np.integer, np.floating, np.bool_)):
                        return obj.item()
                    if isinstance(obj, np.ndarray):
                        return obj.tolist()
                    return super(NumpyEncoder, self).default(obj)
            
            import numpy as np
            
            print(f"DEBUG: Yielding result to frontend...")
            try:
                json_data = json.dumps({'type': 'result', 'data': result_data}, cls=NumpyEncoder)
                yield f"data: {json_data}\n\n"
                print(f"DEBUG: Result yielded successfully")
            except Exception as e:
                print(f"ERROR: Failed to serialize JSON: {e}")
                yield f"data: {json.dumps({'type': 'error', 'content': f'Serialization Error: {str(e)}'})}\n\n"
            
        except Exception as e:
            print(f"Error in chat stream: {e}")
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.get("/api/market_status")
async def get_market_status():
    """Get market status for sidebar widgets"""
    if not agent:
        return {"btc_price": 0, "eth_price": 0, "sentiment": "Unavailable"}
    
    try:
        # Try to get BTC and ETH prices
        btc_data = await asyncio.to_thread(agent.get_live_price, "BTC")
        eth_data = await asyncio.to_thread(agent.get_live_price, "ETH")
        
        # Fetch real Fear & Greed Index
        sentiment = "Neutral"
        try:
            import requests
            def fetch_fgi():
                return requests.get("https://api.alternative.me/fng/", timeout=5)
            
            fgi_response = await asyncio.to_thread(fetch_fgi)
            if fgi_response.status_code == 200:
                data = fgi_response.json()
                fgi_value = data['data'][0]['value']
                fgi_class = data['data'][0]['value_classification']
                sentiment = f"{fgi_class} ({fgi_value})"
        except Exception as e:
            print(f"Error fetching FGI: {e}")
            
        return {
            "btc_price": btc_data['price'] if btc_data else 0,
            "eth_price": eth_data['price'] if eth_data else 0,
            "sentiment": sentiment
        }
    except Exception as e:
        print(f"Error fetching market status: {e}")
        return {"btc_price": 0, "eth_price": 0, "sentiment": "Error"}

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("🚀 Starting Crypto Market Agent Backend API")
    print("="*60)
    print("📡 API will be available at: http://localhost:8000")
    print("📱 Frontend should connect to: http://localhost:8000")
    print("="*60 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
