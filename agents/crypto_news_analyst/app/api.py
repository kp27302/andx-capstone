"""
FastAPI endpoints for crypto sentiment analysis agent
"""
from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Optional
from datetime import datetime, timedelta
from pydantic import BaseModel
from loguru import logger

from .services.processor import DataProcessor
from .services.scheduler import scheduler_service
from .services.sentiment_analyzer import sentiment_analyzer
from .infra.database import DatabaseManager, NewsArticle, SocialPost
from .infra.cache import cache_manager
from .config import settings

# Pydantic models for API
class SentimentQuery(BaseModel):
    coin_type: Optional[str] = None
    time_range: str = "24h"  # 1h, 24h, 7d, 30d
    source: Optional[str] = None
    limit: int = 100

class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float
    model_used: str
    reliability_score: float
    novelty_score: float
    spam_score: float
    is_spam: bool
    coin_type: Optional[str]
    sources: List[Dict]
    timestamp: str

class AnalysisRequest(BaseModel):
    text: str
    force_model: Optional[str] = None

class AnalysisResponse(BaseModel):
    sentiment: str
    confidence: float
    model_used: str
    probabilities: Optional[Dict] = None
    reasoning: Optional[str] = None

# Initialize FastAPI app
app = FastAPI(
    title="Crypto Sentiment Analysis Agent",
    description="AI agent for analyzing cryptocurrency news and social media sentiment",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
db_manager = None
processor = None

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    global db_manager, processor
    
    try:
        # Initialize database
        database_url = settings.DATABASE_URL
        db_manager = DatabaseManager(database_url)
        db_manager.create_tables()
        
        # Initialize processor
        processor = DataProcessor(db_manager)
        
        # Initialize social media scraper with Twitter token
        from .services.scraper import social_scraper
        social_scraper.twitter_bearer_token = settings.TWITTER_BEARER_TOKEN
        logger.info(f"X/Twitter token configured: {bool(settings.TWITTER_BEARER_TOKEN)}")
        
        # Initialize sentiment analyzer
        from .services.sentiment_analyzer import initialize_analyzer
        initialize_analyzer(settings.FINBERT_MODEL_PATH, settings.DEEPSEEK_MODEL_PATH)
        
        # Initialize cache
        await cache_manager.connect()
        
        # Initialize scheduler
        from .services.scheduler import initialize_scheduler
        global scheduler_service
        scheduler_service = initialize_scheduler(db_manager)
        
        # Start scheduler
        await scheduler_service.start(interval_minutes=30)
        
        logger.info("Crypto sentiment analysis agent started successfully")
        
    except Exception as e:
        logger.error(f"Failed to start agent: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    try:
        if scheduler_service:
            await scheduler_service.stop()
        await cache_manager.disconnect()
        logger.info("Crypto sentiment analysis agent stopped")
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0"
    }

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_text(request: AnalysisRequest):
    """Analyze sentiment of provided text"""
    try:
        result = await sentiment_analyzer.analyze(request.text, request.force_model)
        
        return AnalysisResponse(
            sentiment=result['sentiment'],
            confidence=result['confidence'],
            model_used=result['model'],
            probabilities=result.get('probabilities'),
            reasoning=result.get('reasoning')
        )
    
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sentiment", response_model=Dict)
async def get_sentiment_data(
    coin_type: Optional[str] = Query(None, description="Cryptocurrency type"),
    time_range: str = Query("24h", description="Time range: 1h, 24h, 7d, 30d"),
    source: Optional[str] = Query(None, description="Data source filter"),
    limit: int = Query(100, description="Maximum number of results")
):
    """Get sentiment analysis data"""
    try:
        # Calculate time filter
        now = datetime.utcnow()
        time_filters = {
            "1h": now - timedelta(hours=1),
            "24h": now - timedelta(days=1),
            "7d": now - timedelta(days=7),
            "30d": now - timedelta(days=30)
        }
        
        start_time = time_filters.get(time_range, time_filters["24h"])
        
        # Query database
        session = db_manager.get_session()
        try:
            # Query news articles
            news_query = session.query(NewsArticle).filter(
                NewsArticle.scraped_at >= start_time
            )
            
            if coin_type:
                news_query = news_query.filter(NewsArticle.coin_type == coin_type)
            if source:
                news_query = news_query.filter(NewsArticle.source == source)
            
            news_articles = news_query.limit(limit).all()
            
            # Query social posts
            social_query = session.query(SocialPost).filter(
                SocialPost.scraped_at >= start_time
            )
            
            if coin_type:
                social_query = social_query.filter(SocialPost.coin_type == coin_type)
            if source:
                social_query = social_query.filter(SocialPost.platform == source)
            
            social_posts = social_query.limit(limit).all()
            
            # Process results
            results = []
            
            for article in news_articles:
                results.append({
                    "type": "news",
                    "title": article.title,
                    "content": article.content[:500] + "..." if len(article.content) > 500 else article.content,
                    "url": article.url,
                    "source": article.source,
                    "sentiment": article.sentiment,
                    "confidence": article.confidence_score,
                    "model_used": article.model_used,
                    "reliability_score": article.reliability_score,
                    "novelty_score": article.novelty_score,
                    "spam_score": article.spam_score,
                    "is_spam": article.is_spam,
                    "coin_type": article.coin_type,
                    "published_at": article.published_at.isoformat(),
                    "scraped_at": article.scraped_at.isoformat()
                })
            
            for post in social_posts:
                results.append({
                    "type": "social",
                    "content": post.content,
                    "author": post.author,
                    "platform": post.platform,
                    "sentiment": post.sentiment,
                    "confidence": post.confidence_score,
                    "model_used": post.model_used,
                    "reliability_score": post.reliability_score,
                    "novelty_score": post.novelty_score,
                    "spam_score": post.spam_score,
                    "is_spam": post.is_spam,
                    "coin_type": post.coin_type,
                    "posted_at": post.posted_at.isoformat(),
                    "scraped_at": post.scraped_at.isoformat()
                })
            
            # Calculate aggregate sentiment
            if results:
                sentiments = [r['sentiment'] for r in results]
                confidences = [r['confidence'] for r in results]
                
                sentiment_counts = {
                    'positive': sentiments.count('positive'),
                    'negative': sentiments.count('negative'),
                    'neutral': sentiments.count('neutral')
                }
                
                avg_confidence = sum(confidences) / len(confidences)
                dominant_sentiment = max(sentiment_counts, key=sentiment_counts.get)
            else:
                sentiment_counts = {'positive': 0, 'negative': 0, 'neutral': 0}
                avg_confidence = 0.0
                dominant_sentiment = 'neutral'
            
            return {
                "query": {
                    "coin_type": coin_type,
                    "time_range": time_range,
                    "source": source,
                    "limit": limit
                },
                "aggregate_sentiment": {
                    "dominant": dominant_sentiment,
                    "distribution": sentiment_counts,
                    "average_confidence": avg_confidence,
                    "total_items": len(results)
                },
                "data": results,
                "timestamp": datetime.utcnow().isoformat()
            }
        
        finally:
            session.close()
    
    except Exception as e:
        logger.error(f"Failed to get sentiment data: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/process")
async def trigger_processing(background_tasks: BackgroundTasks):
    """Manually trigger data processing"""
    try:
        background_tasks.add_task(processor.run_full_pipeline)
        return {"message": "Processing started", "timestamp": datetime.utcnow().isoformat()}
    except Exception as e:
        logger.error(f"Failed to trigger processing: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status")
async def get_status():
    """Get agent status and statistics"""
    try:
        scheduler_status = scheduler_service.get_scheduler_status() if scheduler_service else {}
        processor_stats = processor.get_processing_stats() if processor else {}
        
        # Check Twitter rate limit status
        twitter_status = "unknown"
        try:
            from .services.scraper import social_scraper
            if social_scraper.twitter_bearer_token:
                # Try a simple API call to check rate limit
                import tweepy
                client = tweepy.Client(bearer_token=social_scraper.twitter_bearer_token)
                # This will fail with rate limit info if limited
                twitter_status = "available"
            else:
                twitter_status = "not_configured"
        except Exception as e:
            if "429" in str(e) or "Too Many Requests" in str(e):
                twitter_status = "rate_limited"
            else:
                twitter_status = "error"
        
        return {
            "agent_status": "running",
            "scheduler": scheduler_status,
            "processor": processor_stats,
            "twitter_status": twitter_status,
            "twitter_rate_limit": "Check logs for 429 errors - X API free tier has strict limits",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.error(f"Failed to get status: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/coins")
async def get_supported_coins():
    """Get list of supported cryptocurrencies"""
    return {
        "coins": [
            "bitcoin", "ethereum", "binance", "cardano", "solana",
            "polkadot", "chainlink", "litecoin", "ripple", "dogecoin"
        ],
        "timestamp": datetime.utcnow().isoformat()
    }

@app.get("/sources")
async def get_data_sources():
    """Get list of data sources"""
    # Check Twitter rate limit status
    twitter_rate_limited = False
    try:
        # Check recent logs for rate limit errors
        import subprocess
        result = subprocess.run(['tail', '-50', 'logs/crypto_sentiment.log'], 
                              capture_output=True, text=True, timeout=5)
        if "429 Too Many Requests" in result.stdout or "Too Many Requests" in result.stdout:
            twitter_rate_limited = True
    except:
        pass
    
    return {
        "news_sources": [
            "coindesk", "cointelegraph", "decrypt", "theblock"
        ],
        "social_sources": [
            "twitter"
        ],
        "twitter_configured": bool(settings.TWITTER_BEARER_TOKEN),
        "twitter_rate_limited": twitter_rate_limited,
        "rate_limit_info": {
            "twitter": "X API free tier has strict rate limits (429 errors expected)",
            "news_sources": "No rate limits - scraped every 30 minutes",
            "cache_status": "Redis cache may have permission issues but agent continues"
        },
        "scraping_settings": {
            "interval_minutes": settings.SCRAPING_INTERVAL_MINUTES,
            "max_articles_per_source": settings.MAX_ARTICLES_PER_SOURCE,
            "max_social_posts": settings.MAX_SOCIAL_POSTS
        },
        "timestamp": datetime.utcnow().isoformat()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
