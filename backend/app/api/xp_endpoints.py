"""API Endpoints for XP and Progress Tracking"""
from fastapi import APIRouter, HTTPException
from app.services.xp_service import XPService

router = APIRouter(prefix="/api/xp", tags=["xp"])


@router.get("/progress")
async def get_progress(user_level: str = "intermediate"):
    """
    Get user progress and XP
    
    Args:
        user_level: User level identifier
    
    Returns:
        Progress data including level, XP, and stats
    """
    try:
        xp_service = XPService(user_id=user_level)
        return xp_service.get_progress()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/reset")
async def reset_progress(user_level: str = "intermediate"):
    """
    Reset user progress (for testing)
    
    Args:
        user_level: User level identifier
    """
    try:
        xp_service = XPService(user_id=user_level)
        xp_service.reset_progress()
        return {"message": "Progress reset successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

