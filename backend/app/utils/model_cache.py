"""Model Caching and Serialization Utilities"""
import os
import hashlib
import pickle
import torch
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class ModelCache:
    """Cache manager for serialized model states"""
    
    def __init__(self, cache_dir: Optional[str] = None):
        """Initialize model cache"""
        if cache_dir:
            self.cache_dir = Path(cache_dir)
        else:
            # Default cache directory
            base_path = Path(__file__).parent.parent.parent
            self.cache_dir = base_path / "data" / "models" / "cache"
        
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Model cache directory: {self.cache_dir}")
    
    def _get_model_hash(self, model_path: Path, quantization: str) -> str:
        """Generate hash for model path and quantization config"""
        # Hash based on model path and quantization
        hash_input = f"{model_path}_{quantization}"
        return hashlib.md5(hash_input.encode()).hexdigest()[:12]
    
    def _get_cache_key(self, model_name: str, quantization: str, model_path: Path) -> str:
        """Generate cache key for model"""
        model_hash = self._get_model_hash(model_path, quantization)
        return f"{model_name}_{quantization}_{model_hash}"
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """Get full path to cache file"""
        return self.cache_dir / f"{cache_key}.pt"
    
    def _get_metadata_path(self, cache_key: str) -> Path:
        """Get path to metadata file"""
        return self.cache_dir / f"{cache_key}.meta"
    
    def _get_model_mtime(self, model_path: Path) -> float:
        """Get model directory modification time"""
        try:
            config_file = model_path / "config.json"
            if config_file.exists():
                return config_file.stat().st_mtime
            return model_path.stat().st_mtime
        except Exception:
            return 0.0
    
    def is_cache_valid(
        self,
        model_name: str,
        quantization: str,
        model_path: Path
    ) -> Tuple[bool, Optional[Path]]:
        """Check if cached model exists and is valid"""
        cache_key = self._get_cache_key(model_name, quantization, model_path)
        cache_path = self._get_cache_path(cache_key)
        metadata_path = self._get_metadata_path(cache_key)
        
        if not cache_path.exists() or not metadata_path.exists():
            return False, None
        
        try:
            # Load metadata
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
            
            # Check if model has been modified
            current_mtime = self._get_model_mtime(model_path)
            cached_mtime = metadata.get('model_mtime', 0.0)
            
            if current_mtime != cached_mtime:
                logger.info(f"Model {model_name} modified, invalidating cache")
                return False, None
            
            # Check cache age (optional - could expire after X days)
            cache_age_days = (datetime.now() - metadata.get('created_at', datetime.now())).days
            if cache_age_days > 30:  # Expire after 30 days
                logger.info(f"Cache for {model_name} expired (age: {cache_age_days} days)")
                return False, None
            
            return True, cache_path
            
        except Exception as e:
            logger.warning(f"Error checking cache validity: {e}")
            return False, None
    
    def save_model_cache(
        self,
        model_name: str,
        quantization: str,
        model_path: Path,
        model: Any,
        tokenizer: Any,
        config: Dict
    ) -> bool:
        """Save model to cache"""
        try:
            cache_key = self._get_cache_key(model_name, quantization, model_path)
            cache_path = self._get_cache_path(cache_key)
            metadata_path = self._get_metadata_path(cache_key)
            
            # Save model state (only save quantized model if applicable)
            # Note: Full model serialization may not work for quantized models
            # We'll cache the model state dict and config instead
            cache_data = {
                'model_state_dict': model.state_dict() if hasattr(model, 'state_dict') else None,
                'model_config': config,
                'quantization': quantization
            }
            
            torch.save(cache_data, cache_path)
            
            # Save metadata
            metadata = {
                'model_name': model_name,
                'model_path': str(model_path),
                'quantization': quantization,
                'model_mtime': self._get_model_mtime(model_path),
                'created_at': datetime.now(),
                'cache_key': cache_key
            }
            
            with open(metadata_path, 'wb') as f:
                pickle.dump(metadata, f)
            
            logger.info(f" Cached model {model_name} ({quantization}) to {cache_path}")
            return True
            
        except Exception as e:
            logger.warning(f"Failed to cache model {model_name}: {e}")
            return False
    
    def load_model_cache(
        self,
        model_name: str,
        quantization: str,
        model_path: Path
    ) -> Optional[Dict]:
        """Load model from cache"""
        is_valid, cache_path = self.is_cache_valid(model_name, quantization, model_path)
        
        if not is_valid or cache_path is None:
            return None
        
        try:
            cache_data = torch.load(cache_path, map_location='cpu')
            logger.info(f" Loaded cached model {model_name} from {cache_path}")
            return cache_data
        except Exception as e:
            logger.warning(f"Failed to load cache for {model_name}: {e}")
            return None
    
    def clear_cache(self, model_name: Optional[str] = None):
        """Clear cache for specific model or all models"""
        if model_name:
            # Clear specific model cache
            pattern = f"{model_name}_"
            for cache_file in self.cache_dir.glob(f"{pattern}*"):
                cache_file.unlink()
                logger.info(f"Cleared cache: {cache_file.name}")
        else:
            # Clear all cache
            for cache_file in self.cache_dir.glob("*.pt"):
                cache_file.unlink()
            for meta_file in self.cache_dir.glob("*.meta"):
                meta_file.unlink()
            logger.info("Cleared all model cache")
    
    def get_cache_info(self) -> Dict:
        """Get information about cached models"""
        cache_files = list(self.cache_dir.glob("*.pt"))
        total_size = sum(f.stat().st_size for f in cache_files)
        
        return {
            'cache_dir': str(self.cache_dir),
            'cached_models': len(cache_files),
            'total_size_mb': total_size / (1024 * 1024),
            'cache_files': [f.name for f in cache_files]
        }

# Global cache instance
_model_cache: Optional[ModelCache] = None

def get_model_cache() -> ModelCache:
    """Get or create global model cache instance"""
    global _model_cache
    if _model_cache is None:
        _model_cache = ModelCache()
    return _model_cache

