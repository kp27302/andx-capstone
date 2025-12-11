from fastapi import APIRouter, HTTPException
from typing import Optional, List, Dict
from datetime import datetime, timedelta
from app.services.market_data_service import market_data_service
from app.agents.market_agent import MarketAgent
from pydantic import BaseModel

router = APIRouter()
agent = MarketAgent()

class MarketDataRequest(BaseModel):
    symbol: str = "BTC"
    days: int = 30

@router.get("/api/live-price/{symbol}")
async def get_live_price(symbol: str):
    """Get real-time live price for a symbol"""
    try:
        live_data = await market_data_service.fetch_live_price(symbol)
        if not live_data:
            raise HTTPException(status_code=500, detail="Failed to fetch live price")
        return live_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/market-data")
async def get_market_data(request: MarketDataRequest):
    """Get market data with technical indicators"""
    try:
        token = agent.collect_and_process_data(
            symbol=request.symbol,
            start_date=datetime.now() - timedelta(days=request.days),
            end_date=datetime.now()
        )
        
        # Get current values
        indicators = token.indicators if hasattr(token, 'indicators') else {}
        data = token.data if hasattr(token, 'data') else None
        
        current_rsi = float(indicators['rsi'].iloc[-1]) if 'rsi' in indicators else None
        current_macd = float(indicators['macd'].iloc[-1]) if 'macd' in indicators else None
        current_sma20 = float(indicators['sma_20'].iloc[-1]) if 'sma_20' in indicators else None
        current_sma50 = float(indicators['sma_50'].iloc[-1]) if 'sma_50' in indicators else None
        
        latest_price = float(data['close'].iloc[-1]) if data is not None else 0.0
        latest_volume = float(data['volume'].iloc[-1]) if data is not None else 0.0
        
        return {
            "symbol": token.symbol if hasattr(token, 'symbol') else request.symbol,
            "data_points": len(data) if data is not None else 0,
            "indicators": {
                "rsi": current_rsi,
                "macd": current_macd,
                "sma_20": current_sma20,
                "sma_50": current_sma50,
            },
            "latest_price": latest_price,
            "latest_volume": latest_volume
        }
    except Exception as e:
        print(f"Error getting market data: {e}")
        raise HTTPException(status_code=500, detail=str(e))
