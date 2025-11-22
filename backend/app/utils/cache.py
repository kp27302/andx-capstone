"""Multi-layer caching system for performance optimization"""
import redis
import json
import hashlib
from functools import wraps
from typing import Any, Callable, Optional
import pandas as pd
from datetime import datetime, timedelta
import pickle
import os

class CacheManager:
    """Multi-layer caching with TTL and intelligent invalidation"""
    
    def __init__(self, redis_host: str = 'localhost', redis_port: int = 6379, redis_db: int = 0):
        try:
            self.redis_client = redis.Redis(
                host=redis_host, 
                port=redis_port, 
                db=redis_db,
                decode_responses=False  # Keep binary for pickle
            )
            self.redis_available = True
        except Exception as e:
            print(f"⚠️ Redis not available: {e}. Using memory cache only.")
            self.redis_available = False
        
        self.memory_cache = {}  # In-memory cache for hot data
        self.cache_ttl = {
            'market_data': 300,  # 5 minutes
            'onchain_data': 600,  # 10 minutes
            'sentiment_data': 180,  # 3 minutes
            'predictions': 60,  # 1 minute
            'agent_outputs': 300,  # 5 minutes
            'technical_indicators': 600,  # 10 minutes
        }
        self.cache_stats = {
            'hits': 0,
            'misses': 0,
            'sets': 0
        }
    
    def cache_key(self, prefix: str, *args, **kwargs) -> str:
        """Generate deterministic cache key"""
        key_data = f"{prefix}:{str(args)}:{str(sorted(kwargs.items()))}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def get(self, key: str, use_memory: bool = True) -> Optional[Any]:
        """Get from cache (memory first, then Redis)"""
        # Check memory cache first (fastest)
        if use_memory and key in self.memory_cache:
            data, expiry = self.memory_cache[key]
            if datetime.now() < expiry:
                self.cache_stats['hits'] += 1
                return data
            else:
                # Expired, remove from memory
                del self.memory_cache[key]
        
        # Check Redis
        if self.redis_available:
            try:
                cached = self.redis_client.get(key)
                if cached:
                    # Try to unpickle (for complex objects)
                    try:
                        data = pickle.loads(cached)
                    except:
                        # Fallback to JSON
                        data = json.loads(cached.decode('utf-8'))
                    
                    # Also store in memory cache for faster access
                    if use_memory:
                        ttl = self._get_ttl_for_key(key)
                        self.memory_cache[key] = (data, datetime.now() + timedelta(seconds=min(ttl, 60)))
                    
                    self.cache_stats['hits'] += 1
                    return data
            except Exception as e:
                print(f"⚠️ Redis get error: {e}")
        
        self.cache_stats['misses'] += 1
        return None
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None, use_memory: bool = True):
        """Set cache value in both memory and Redis"""
        if ttl is None:
            ttl = self._get_ttl_for_key(key)
        
        # Store in memory (with shorter TTL to prevent memory bloat)
        if use_memory:
            memory_ttl = min(ttl, 300)  # Max 5 minutes in memory
            self.memory_cache[key] = (value, datetime.now() + timedelta(seconds=memory_ttl))
        
        # Store in Redis
        if self.redis_available:
            try:
                # Try to pickle (for complex objects like DataFrames)
                try:
                    serialized = pickle.dumps(value)
                except:
                    # Fallback to JSON
                    serialized = json.dumps(value, default=str).encode('utf-8')
                
                self.redis_client.setex(key, ttl, serialized)
                self.cache_stats['sets'] += 1
            except Exception as e:
                print(f"⚠️ Redis set error: {e}")
    
    def _get_ttl_for_key(self, key: str) -> int:
        """Get TTL for key based on prefix"""
        for prefix, ttl in self.cache_ttl.items():
            if key.startswith(prefix):
                return ttl
        return 300  # Default 5 minutes
    
    def invalidate(self, pattern: str = None, key: str = None):
        """Invalidate cache entries"""
        if key:
            # Invalidate specific key
            if key in self.memory_cache:
                del self.memory_cache[key]
            if self.redis_available:
                self.redis_client.delete(key)
        elif pattern:
            # Invalidate by pattern
            if self.redis_available:
                keys = self.redis_client.keys(pattern)
                if keys:
                    self.redis_client.delete(*keys)
            # Clear memory cache entries matching pattern
            self.memory_cache = {k: v for k, v in self.memory_cache.items() if pattern not in k}
    
    def clear(self):
        """Clear all cache"""
        self.memory_cache.clear()
        if self.redis_available:
            self.redis_client.flushdb()
    
    def get_stats(self) -> dict:
        """Get cache statistics"""
        total_requests = self.cache_stats['hits'] + self.cache_stats['misses']
        hit_rate = (self.cache_stats['hits'] / total_requests * 100) if total_requests > 0 else 0
        
        return {
            'hits': self.cache_stats['hits'],
            'misses': self.cache_stats['misses'],
            'sets': self.cache_stats['sets'],
            'hit_rate': hit_rate,
            'memory_cache_size': len(self.memory_cache),
            'redis_available': self.redis_available
        }
    
    def cached(self, prefix: str, ttl: Optional[int] = None):
        """Decorator for caching function results"""
        def decorator(func: Callable):
            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                cache_key = self.cache_key(prefix, *args, **kwargs)
                cached_result = self.get(cache_key)
                if cached_result is not None:
                    return cached_result
                
                result = await func(*args, **kwargs)
                self.set(cache_key, result, ttl)
                return result
            
            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                cache_key = self.cache_key(prefix, *args, **kwargs)
                cached_result = self.get(cache_key)
                if cached_result is not None:
                    return cached_result
                
                result = func(*args, **kwargs)
                self.set(cache_key, result, ttl)
                return result
            
            # Return appropriate wrapper based on function type
            import asyncio
            if asyncio.iscoroutinefunction(func):
                return async_wrapper
            else:
                return sync_wrapper
        return decorator

# Global cache manager instance
cache_manager = CacheManager()

