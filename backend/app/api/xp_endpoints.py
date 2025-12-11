from fastapi import APIRouter
from typing import Dict, List

router = APIRouter()

@router.get("/api/xp/progress/{user_id}")
async def get_xp_progress(user_id: str):
    """Get user XP progress"""
    # Mock implementation since DB service is not available
    return {
        "user_id": user_id,
        "level": 5,
        "xp": 1250,
        "next_level_xp": 2000,
        "progress_pct": 62.5
    }

@router.get("/api/xp/leaderboard")
async def get_leaderboard():
    """Get XP leaderboard"""
    return {
        "leaderboard": [
            {"rank": 1, "user_id": "ProTrader", "xp": 15000, "level": 25},
            {"rank": 2, "user_id": "CryptoWhale", "xp": 12000, "level": 22},
            {"rank": 3, "user_id": "Hodler", "xp": 8000, "level": 18}
        ]
    }
