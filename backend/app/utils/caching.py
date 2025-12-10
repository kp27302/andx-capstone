"""Unified Caching Module.

Consolidates:
- CacheManager (Data/Redis Caching)
- ModelCache (Model Serialization/Versioning)
"""
import redis
import json
import hashlib
import pickle
import torch
import logging
from functools import wraps
from typing import Any, Callable, Optional, Dict, Tuple
from pathlib import Path
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

# =============================================================================
# Cache Manager (General Data)
# =============================================================================

class CacheManager:
    """Multi-layer caching with TTL and intelligent invalidation"""
    
    def __init__(self, redis_host: str = 'localhost', redis_port: int = 6379, redis_db: int = 0):
        try:
            self.redis_client = redis.Redis(
                host=redis_host, 
                port=redis_port, 
                db=redis_db,
                decode_responses=False
            )
            self.redis_available = True
        except Exception as e:
            logger.warning(f"Redis not available: {e}. Using memory cache only.")
            self.redis_available = False
        
        self.memory_cache = {}
        self.cache_ttl = {
            'market_data': 300,
            'onchain_data': 600,
            'sentiment_data': 180,
            'predictions': 60,
            'agent_outputs': 300,
            'technical_indicators': 600,
        }
        self.cache_stats = {'hits': 0, 'misses': 0, 'sets': 0}

    def cache_key(self, prefix: str, *args, **kwargs) -> str:
        key_data = f"{prefix}:{str(args)}:{str(sorted(kwargs.items()))}"
        return hashlib.md5(key_data.encode()).hexdigest()

    def get(self, key: str, use_memory: bool = True) -> Optional[Any]:
        if use_memory and key in self.memory_cache:
            data, expiry = self.memory_cache[key]
            if datetime.now() < expiry:
                self.cache_stats['hits'] += 1
                return data
            del self.memory_cache[key]
        
        if self.redis_available:
            try:
                cached = self.redis_client.get(key)
                if cached:
                    try: data = pickle.loads(cached)
                    except: data = json.loads(cached.decode('utf-8'))
                    
                    if use_memory:
                        ttl = self._get_ttl_for_key(key)
                        self.memory_cache[key] = (data, datetime.now() + timedelta(seconds=min(ttl, 60)))
                    
                    self.cache_stats['hits'] += 1
                    return data
            except Exception as e:
                logger.warning(f"Redis get error: {e}")
        
        self.cache_stats['misses'] += 1
        return None

    def set(self, key: str, value: Any, ttl: Optional[int] = None, use_memory: bool = True):
        if ttl is None: ttl = self._get_ttl_for_key(key)
        
        if use_memory:
            self.memory_cache[key] = (value, datetime.now() + timedelta(seconds=min(ttl, 300)))
        
        if self.redis_available:
            try:
                try: serialized = pickle.dumps(value)
                except: serialized = json.dumps(value, default=str).encode('utf-8')
                self.redis_client.setex(key, ttl, serialized)
                self.cache_stats['sets'] += 1
            except Exception as e:
                logger.warning(f"Redis set error: {e}")

    def _get_ttl_for_key(self, key: str) -> int:
        for prefix, ttl in self.cache_ttl.items():
            if key.startswith(prefix): return ttl
        return 300

    def get_stats(self) -> dict:
        total = self.cache_stats['hits'] + self.cache_stats['misses']
        return {
            'hits': self.cache_stats['hits'],
            'misses': self.cache_stats['misses'],
            'hit_rate': (self.cache_stats['hits'] / total * 100) if total > 0 else 0,
            'memory_size': len(self.memory_cache)
        }


# =============================================================================
# Model Cache (Heavy Objects)
# =============================================================================

class ModelCache:
    """Cache manager for serialized model states"""
    
    def __init__(self, cache_dir: Optional[str] = None):
        if cache_dir: self.cache_dir = Path(cache_dir)
        else:
            base_path = Path(__file__).parent.parent.parent
            self.cache_dir = base_path / "data" / "models" / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_key(self, model_name: str, quantization: str, model_path: Path) -> str:
        h = hashlib.md5(f"{model_path}_{quantization}".encode()).hexdigest()[:12]
        return f"{model_name}_{quantization}_{h}"

    def is_cache_valid(self, model_name: str, quantization: str, model_path: Path) -> Tuple[bool, Optional[Path]]:
        key = self._get_cache_key(model_name, quantization, model_path)
        path = self.cache_dir / f"{key}.pt"
        meta_path = self.cache_dir / f"{key}.meta"
        
        if not path.exists() or not meta_path.exists(): return False, None
        
        try:
            with open(meta_path, 'rb') as f: metadata = pickle.load(f)
            
            # Simple modification check
            current_mtime = 0.0
            try:
                config_file = model_path / "config.json"
                current_mtime = config_file.stat().st_mtime if config_file.exists() else model_path.stat().st_mtime
            except: pass
            
            if current_mtime != metadata.get('model_mtime', 0.0): return False, None
            if (datetime.now() - metadata.get('created_at', datetime.now())).days > 30: return False, None
            
            return True, path
        except: return False, None

    def save_model_cache(self, model_name: str, quantization: str, model_path: Path, model: Any, tokenizer: Any, config: Dict) -> bool:
        try:
            key = self._get_cache_key(model_name, quantization, model_path)
            path = self.cache_dir / f"{key}.pt"
            
            cache_data = {
                'model_state_dict': model.state_dict() if hasattr(model, 'state_dict') else None,
                'model_config': config,
                'quantization': quantization
            }
            torch.save(cache_data, path)
            
            mtime = 0.0
            try: mtime = (model_path / "config.json").stat().st_mtime
            except: pass
                
            with open(self.cache_dir / f"{key}.meta", 'wb') as f:
                pickle.dump({
                    'model_name': model_name, 'model_path': str(model_path),
                    'quantization': quantization, 'model_mtime': mtime,
                    'created_at': datetime.now()
                }, f)
            return True
        except Exception as e:
            logger.warning(f"Failed to cache model {model_name}: {e}")
            return False

    def load_model_cache(self, model_name: str, quantization: str, model_path: Path) -> Optional[Dict]:
        valid, path = self.is_cache_valid(model_name, quantization, model_path)
        if not valid: return None
        try:
            return torch.load(path, map_location='cpu')
        except: return None


# =============================================================================
# Global Instances
# =============================================================================

cache_manager = CacheManager()

_model_cache = None
def get_model_cache() -> ModelCache:
    global _model_cache
    if _model_cache is None: _model_cache = ModelCache()
    return _model_cache
