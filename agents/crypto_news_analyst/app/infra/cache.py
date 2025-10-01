"""
Redis cache management
"""
import json
import asyncio
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
import redis.asyncio as redis
from loguru import logger

class CacheManager:
    def __init__(self, redis_url: str = "redis://kartik:test@127.0.0.1:6379/0"):
        self.redis_url = redis_url
        self.redis_client = None
    
    async def connect(self):
        """Initialize Redis connection"""
        try:
            self.redis_client = redis.from_url(self.redis_url, decode_responses=True)
            await self.redis_client.ping()
            logger.info("Connected to Redis")
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}")
            logger.info("Continuing without Redis cache")
            self.redis_client = None
    
    async def disconnect(self):
        """Close Redis connection"""
        if self.redis_client:
            await self.redis_client.close()
    
    async def set_cache(self, key: str, value: Any, ttl: int = 3600) -> bool:
        """Set cache with TTL"""
        if not self.redis_client:
            logger.warning("Redis client not available, skipping cache")
            return False
        try:
            serialized_value = json.dumps(value, default=str)
            await self.redis_client.setex(key, ttl, serialized_value)
            logger.debug(f"Cache set successfully: {key}")
            return True
        except Exception as e:
            logger.warning(f"Failed to set cache {key}: {e} - continuing without cache")
            return False
    
    async def get_cache(self, key: str) -> Optional[Any]:
        """Get cache value"""
        if not self.redis_client:
            return None
        try:
            value = await self.redis_client.get(key)
            if value:
                return json.loads(value)
            return None
        except Exception as e:
            logger.error(f"Failed to get cache {key}: {e}")
            return None
    
    async def delete_cache(self, key: str) -> bool:
        """Delete cache key"""
        if not self.redis_client:
            return False
        try:
            await self.redis_client.delete(key)
            return True
        except Exception as e:
            logger.error(f"Failed to delete cache {key}: {e}")
            return False
    
    async def get_sentiment_cache(self, coin_type: str, time_range: str = "24h") -> Optional[Dict]:
        """Get cached sentiment data for a coin"""
        cache_key = f"sentiment:{coin_type}:{time_range}"
        return await self.get_cache(cache_key)
    
    async def set_sentiment_cache(self, coin_type: str, sentiment_data: Dict, time_range: str = "24h", ttl: int = 1800) -> bool:
        """Cache sentiment data for a coin"""
        cache_key = f"sentiment:{coin_type}:{time_range}"
        return await self.set_cache(cache_key, sentiment_data, ttl)
    
    async def get_news_cache(self, source: str, limit: int = 100) -> Optional[List[Dict]]:
        """Get cached news articles"""
        cache_key = f"news:{source}:{limit}"
        return await self.get_cache(cache_key)
    
    async def set_news_cache(self, source: str, news_data: List[Dict], limit: int = 100, ttl: int = 1800) -> bool:
        """Cache news articles"""
        cache_key = f"news:{source}:{limit}"
        return await self.set_cache(cache_key, news_data, ttl)
    
    async def get_social_cache(self, platform: str, coin_type: str = None) -> Optional[List[Dict]]:
        """Get cached social posts"""
        cache_key = f"social:{platform}:{coin_type or 'all'}"
        return await self.get_cache(cache_key)
    
    async def set_social_cache(self, platform: str, social_data: List[Dict], coin_type: str = None, ttl: int = 1800) -> bool:
        """Cache social posts"""
        cache_key = f"social:{platform}:{coin_type or 'all'}"
        return await self.set_cache(cache_key, social_data, ttl)
    
    async def clear_expired_cache(self):
        """Clear expired cache entries"""
        try:
            # Redis automatically handles TTL, but we can clean up manually if needed
            await self.redis_client.flushdb()
            logger.info("Cleared expired cache")
        except Exception as e:
            logger.error(f"Failed to clear cache: {e}")

# Global cache manager instance
cache_manager = CacheManager()
