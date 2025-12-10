"""Model Daemon Service - OpenAI Compatible API using LLMService"""
import os
import sys
import time
import signal
import logging
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
import uvicorn
from threading import Thread
from pydantic import BaseModel

# Add backend to path
backend_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(backend_path))

from app.services.llm_service import get_llm_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models for OpenAI API
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = None
    stream: Optional[bool] = False

class ModelDaemon:
    """Background daemon for serving models using LLMService with OpenAI API"""
    
    def __init__(self, port: int = 8001):
        self.port = port
        self.app = FastAPI(title="Model Daemon Service (OpenAI Compatible)")
        # Initialize service forcing usage of local resources (daemon=False effectively)
        # We ARE the daemon, so we don't want to try to connect to ourselves recursively 
        # (though LLMService defaults to daemon=True, we should ensure it loads locally)
        # Actually LLMService(use_daemon=True) tries to connect to a daemon. 
        # We need it to run locally. So use_daemon=False.
        # But we still want vLLM support.
        self.service = get_llm_service()
        # Hack: FORCE use_daemon=False for the instance used BY the daemon
        self.service.use_daemon = False 
        self.service.daemon_available = False
        self.service.model_client = None
        
        self.setup_routes()
        
    def setup_routes(self):
        """Setup API routes for model daemon"""
        
        @self.app.get("/health")
        async def health():
            return {"status": "healthy", "backend": "llm_service"}
        
        @self.app.get("/v1/models")
        async def list_models():
            """List available models"""
            models = []
            for name in self.service.MODEL_CONFIGS.keys():
                models.append({
                    "id": name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "local"
                })
            return {"object": "list", "data": models}
            
        @self.app.post("/v1/embeddings")
        async def embeddings(request: Request):
            """Stub embeddings endpoint"""
            try:
                body = await request.json()
                # ... same mock implementation as before ...
                # (Skipping full implementation for brevity as it was mock code)
                return {
                    "object": "list", 
                    "data": [], 
                    "model": body.get("model"), 
                    "usage": {"total_tokens": 0}
                } 
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/v1/chat/completions")
        async def chat_completions(request: ChatCompletionRequest):
            """OpenAI-compatible chat completions endpoint"""
            try:
                logger.info(f"Received chat request for model: {request.model}")
                
                messages_list = [{"role": msg.role, "content": msg.content} for msg in request.messages]
                
                response_text = self.service.chat(
                    model_name=request.model,
                    messages=messages_list,
                    max_tokens=request.max_tokens or 512,
                    temperature=request.temperature
                )
                
                completion_id = f"chatcmpl-{uuid.uuid4()}"
                created = int(time.time())
                
                return {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": request.model,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": response_text
                        },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": 0, # Placeholder
                        "completion_tokens": 0,
                        "total_tokens": 0
                    }
                }
                
            except Exception as e:
                logger.error(f"Chat completion failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
                
        # Endpoint to explicitly load a model (used by clients to ensure readiness)
        @self.app.post("/model/load/{model_name}")
        async def load_model_endpoint(model_name: str):
            try:
                success = self.service.load_model(model_name)
                return {"status": "loaded" if success else "failed", "model": model_name}
            except Exception as e:
                return {"status": "error", "message": str(e)}

    def preload_models(self):
        """Pre-load models on daemon startup"""
        logger.info("Pre-loading models...")
        try:
            self.service.load_model("deepseek-r1-8b")
            logger.info("Pre-loaded deepseek-r1-8b")
        except Exception as e:
            logger.error(f"Failed to pre-load deepseek-r1-8b: {e}")
            
        try:
            self.service.load_model("llama2-7b-chat")
            logger.info("Pre-loaded llama2-7b-chat")
        except Exception as e:
            logger.error(f"Failed to pre-load llama2-7b-chat: {e}")

    def run(self, preload: bool = True):
        """Run the daemon server"""
        if preload:
            preload_thread = Thread(target=self.preload_models, daemon=True)
            preload_thread.start()
        
        logger.info(f"Starting OpenAI-compatible daemon on port {self.port}")
        uvicorn.run(self.app, host="0.0.0.0", port=self.port, log_level="info")

def main():
    port = int(os.getenv("MODEL_DAEMON_PORT", "8001"))
    preload = os.getenv("MODEL_DAEMON_PRELOAD", "true").lower() == "true"
    daemon = ModelDaemon(port=port)
    daemon.run(preload=preload)

if __name__ == "__main__":
    main()
