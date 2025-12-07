"""API Endpoints for Price Data (Frontend/Chat UI)"""
from fastapi import APIRouter, HTTPException
from typing import List, Optional
from app.services.price_service import PriceService

router = APIRouter(prefix="/api/prices", tags=["prices"])
price_service = PriceService()


@router.get("/live")
async def get_live_prices(
    symbols: Optional[str] = "BTC,ETH",
    vs_currency: str = "usd"
):
    """
    Get live prices for cryptocurrencies
    
    Args:
        symbols: Comma-separated list of symbols (e.g., "BTC,ETH,BNB")
        vs_currency: Target currency (default: usd)
    
    Returns:
        Live price data formatted for UI
    """
    try:
        symbol_list = [s.strip().upper() for s in symbols.split(",")]
        return price_service.get_live_prices(symbol_list, vs_currency)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/market-overview")
async def get_market_overview(
    limit: int = 10,
    vs_currency: str = "usd"
):
    """
    Get market overview for top cryptocurrencies
    
    Args:
        limit: Number of top coins to return (default: 10)
        vs_currency: Target currency (default: usd)
    
    Returns:
        Market overview data
    """
    try:
        return price_service.get_market_overview(limit, vs_currency)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{symbol}")
async def get_price_summary(
    symbol: str,
    vs_currency: str = "usd"
):
    """
    Get detailed price summary for a cryptocurrency
    
    Args:
        symbol: Cryptocurrency symbol (BTC, ETH, etc.)
        vs_currency: Target currency (default: usd)
    
    Returns:
        Detailed price information
    """
    try:
        return price_service.get_price_summary(symbol.upper(), vs_currency)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{symbol}/chat")
async def get_price_for_chat(
    symbol: str,
    vs_currency: str = "usd"
):
    """
    Get price information formatted for chat UI
    
    Args:
        symbol: Cryptocurrency symbol (BTC, ETH, etc.)
        vs_currency: Target currency (default: usd)
    
    Returns:
        Formatted string for chat display
    """
    try:
        message = price_service.format_price_for_chat(symbol.upper(), vs_currency)
        return {"message": message, "symbol": symbol.upper()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

