"""Model Client - Interface to communicate with Model Daemon"""
import os
import requests
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)

def get_model_client() -> Optional['ModelClient']:
    """Get or create global model client instance"""
    global _model_client
    if _model_client is None:
        use_daemon = os.getenv("USE_MODEL_DAEMON", "true").lower() == "true"
        if use_daemon:
            _model_client = ModelClient()
            if _model_client.is_available():
                logger.info(" Model daemon client connected")
            else:
                logger.warning("WARNING:  Model daemon not available, will use direct loading")
                _model_client = None
    return _model_client

# Global client instance
_model_client: Optional['ModelClient'] = None

class ModelClient:
    """Client for communicating with model daemon"""
    
    def __init__(self, daemon_url: Optional[str] = None):
        """Initialize model client"""
        if daemon_url:
            self.daemon_url = daemon_url.rstrip('/')
        else:
            port = os.getenv("MODEL_DAEMON_PORT", "8001")
            self.daemon_url = f"http://localhost:{port}"
        
        self.timeout = 30
        self._available = None
    
    def is_available(self) -> bool:
        """Check if daemon is available"""
        if self._available is not None:
            return self._available
        
        try:
            response = requests.get(
                f"{self.daemon_url}/health",
                timeout=2
            )
            self._available = response.status_code == 200
            return self._available
        except Exception:
            self._available = False
            return False
    
    def check_model_status(self, model_name: str) -> Dict:
        """Check if model is loaded in daemon"""
        try:
            response = requests.get(
                f"{self.daemon_url}/model/status/{model_name}",
                timeout=2
            )
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            logger.debug(f"Could not check model status: {e}")
        return {"loaded": False}
    
    def load_model(self, model_name: str) -> bool:
        """Request daemon to load a model"""
        try:
            response = requests.post(
                f"{self.daemon_url}/model/load/{model_name}",
                timeout=60  # Model loading can take time
            )
            if response.status_code == 200:
                data = response.json()
                return data.get("status") in ["loaded", "already_loaded"]
        except Exception as e:
            logger.warning(f"Failed to load model via daemon: {e}")
        return False
    
    def generate(
        self,
        model_name: str,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7
    ) -> Optional[str]:
        """Generate text using daemon model"""
        try:
            response = requests.post(
                f"{self.daemon_url}/model/generate",
                json={
                    "model_name": model_name,
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "temperature": temperature
                },
                timeout=self.timeout
            )
            if response.status_code == 200:
                data = response.json()
                return data.get("response")
            else:
                logger.error(f"Generation failed: {response.status_code} - {response.text}")
        except Exception as e:
            logger.error(f"Generation request failed: {e}")
        return None


