"""Model Daemon Service - OpenAI Compatible API using LocalLLMManager"""
import os
import sys
import time
import signal
import logging
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn
from threading import Thread
from pydantic import BaseModel

# Add backend to path
backend_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(backend_path))

from app.utils.local_llm_manager import LocalLLMManager
from app.utils.gpu_manager import GPUMemoryManager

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
    """Background daemon for serving models using LocalLLMManager with OpenAI API"""
    
    def __init__(self, port: int = 8001):
        self.port = port
        self.app = FastAPI(title="Model Daemon Service (OpenAI Compatible)")
        self.manager = LocalLLMManager()
        self.setup_routes()
        
    def setup_routes(self):
        """Setup API routes for model daemon"""
        
        @self.app.get("/health")
        async def health():
            return {"status": "healthy", "backend": "transformers"}
        
        @self.app.get("/v1/models")
        async def list_models():
            """List available models"""
            models = []
            for name, config in self.manager.MODEL_CONFIGS.items():
                models.append({
                    "id": name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "local"
                })
            return {"object": "list", "data": models}
            
        @self.app.post("/v1/embeddings")
        async def embeddings(request: Request):
            """Stub embeddings endpoint - returns mock embeddings"""
            try:
                body = await request.json()
                input_text = body.get("input", "")
                model = body.get("model", "text-embedding-ada-002")
                
                # Return mock embeddings (1536 dimensions for ada-002 compatibility)
                # In production, you'd use a real embedding model
                import hashlib
                import numpy as np
                
                # Generate deterministic mock embedding from hash
                text_hash = hashlib.md5(str(input_text).encode()).digest()
                np.random.seed(int.from_bytes(text_hash[:4], 'big'))
                embedding = np.random.randn(1536).tolist()
                
                if isinstance(input_text, list):
                    embeddings = [embedding for _ in input_text]
                else:
                    embeddings = [embedding]
                
                return {
                    "object": "list",
                    "data": [
                        {
                            "object": "embedding",
                            "embedding": emb,
                            "index": i
                        }
                        for i, emb in enumerate(embeddings)
                    ],
                    "model": model,
                    "usage": {
                        "prompt_tokens": len(str(input_text).split()),
                        "total_tokens": len(str(input_text).split())
                    }
                }
            except Exception as e:
                logger.error(f"Embeddings failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/v1/chat/completions")
        async def chat_completions(request: ChatCompletionRequest):
            """OpenAI-compatible chat completions endpoint"""
            try:
                logger.info(f"Received chat request for model: {request.model}")
                
                # Ensure model is loaded
                # LocalLLMManager handles loading internally, but we can explicitly check/load if needed
                # For now, we rely on its auto-loading mechanism or pre-loading
                
                # Convert messages to prompt or use manager's chat method
                # LocalLLMManager has generate_response which takes a prompt
                # We need to format messages into a prompt
                
                # Simple prompt formatting for DeepSeek/Llama
                # Note: LocalLLMManager might have a chat method? 
                # Checking viewed files: LocalLLMManager has generate_response(prompt, ...)
                # It does NOT seem to have a chat method exposed directly in the viewed snippet.
                # But it has `_format_prompt`? No, I need to format it myself or use a utility.
                
                # Convert Pydantic messages to dicts
                messages_list = [{"role": msg.role, "content": msg.content} for msg in request.messages]
                
                # Generate using manager's chat method
                response_text = self.manager.chat(
                    model_name=request.model,
                    messages=messages_list,
                    max_tokens=request.max_tokens or 512,
                    temperature=request.temperature
                )
                
                # Construct OpenAI response
                completion_id = f"chatcmpl-{uuid.uuid4()}"
                created = int(time.time())
                
                # Calculate usage (rough estimate)
                prompt_text = " ".join([m["content"] for m in messages_list])
                prompt_tokens = len(prompt_text.split())
                completion_tokens = len(response_text.split())
                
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
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens
                    }
                }
                
            except Exception as e:
                logger.error(f"Chat completion failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))

    def preload_models(self):
        """Pre-load models on daemon startup"""
        logger.info("Pre-loading models...")
        GPUMemoryManager.free_gpu_memory()
        
        # Pre-load DeepSeek (Priority for Agents)
        try:
            self.manager.load_model("deepseek-r1-8b")
            logger.info("Pre-loaded deepseek-r1-8b")
        except Exception as e:
            logger.error(f"Failed to pre-load deepseek-r1-8b: {e}")

        # Pre-load Llama 2 (For General Chat)
        try:
            self.manager.load_model("llama2-7b-chat")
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
    
    def signal_handler(sig, frame):
        logger.info("Shutting down model daemon...")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    daemon.run(preload=preload)

if __name__ == "__main__":
    main()
