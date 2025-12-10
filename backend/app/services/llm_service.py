"""Unified LLM Service.

Consolidates:
- vLLM Manager & Wrapper
- Local LLM Manager & Wrapper
- Model Daemon Client

Provides a single interface for loading and using LLMs via:
1. Model Daemon (Remote/Local Process)
2. Direct vLLM (In-process, high performance)
3. Direct Transformers (In-process, fallback)
"""
import os
import requests
import asyncio
import logging
import uuid
import torch
from typing import Optional, Dict, List, Any, Union
from pathlib import Path
from pydantic import Field

# --- Dependencies Check ---
try:
    from vllm import LLM as VLLM_LLM, SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False

try:
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        pipeline,
        BitsAndBytesConfig
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    from langchain_core.language_models.llms import BaseLLM
    from langchain_core.callbacks.manager import CallbackManagerForLLMRun
    from langchain_core.outputs import LLMResult, Generation
    LANGCHAIN_AVAILABLE = True
except ImportError:
    try:
        from langchain.llms.base import LLM as BaseLLM
        from langchain.callbacks.manager import CallbackManagerForLLMRun
        from langchain.schema import LLMResult, Generation
        LANGCHAIN_AVAILABLE = True
    except ImportError:
        LANGCHAIN_AVAILABLE = False
        BaseLLM = object
        CallbackManagerForLLMRun = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Model Client (Daemon) ---

class ModelClient:
    """Client for communicating with an external model daemon"""
    
    def __init__(self, daemon_url: Optional[str] = None):
        if daemon_url:
            self.daemon_url = daemon_url.rstrip('/')
        else:
            port = os.getenv("MODEL_DAEMON_PORT", "8001")
            self.daemon_url = f"http://localhost:{port}"
        
        self.timeout = 30
        self._available = None
    
    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            response = requests.get(f"{self.daemon_url}/health", timeout=2)
            self._available = response.status_code == 200
            return self._available
        except Exception:
            self._available = False
            return False
    
    def load_model(self, model_name: str) -> bool:
        try:
            response = requests.post(
                f"{self.daemon_url}/model/load/{model_name}",
                timeout=60
            )
            if response.status_code == 200:
                data = response.json()
                return data.get("status") in ["loaded", "already_loaded"]
        except Exception as e:
            logger.warning(f"Failed to load model via daemon: {e}")
        return False

    def generate(self, model_name: str, prompt: str, **kwargs) -> Optional[str]:
        try:
            response = requests.post(
                f"{self.daemon_url}/model/generate",
                json={
                    "model_name": model_name,
                    "prompt": prompt,
                    "max_tokens": kwargs.get("max_tokens", 512),
                    "temperature": kwargs.get("temperature", 0.7)
                },
                timeout=self.timeout
            )
            if response.status_code == 200:
                return response.json().get("response")
        except Exception as e:
            logger.error(f"Daemon generation failed: {e}")
        return None


# --- LLM Service ---

class LLMService:
    """Unified service for LLM management"""
    
    MODEL_CONFIGS = {
        "llama2-7b-chat": {
            "path": "llm-models/Llama-2-7b-chat-hf",
            "type": "llama",
            "max_tokens": 2048,
            "temperature": 0.7,
            "quantization": "8bit"
        },
        "deepseek-r1-8b": {
            "path": "llm-models/DeepSeek-R1-Distill-Llama-8B",
            "type": "llama",
            "max_tokens": 4096,
            "temperature": 0.7,
            "quantization": "8bit"
        },
        "qwen2.5-32b": {
            "path": "llm-models/qwen2.5-32b-instruct/Qwen2.5-32B-Instruct",
            "type": "qwen",
            "max_tokens": 8192,
            "temperature": 0.7,
            "quantization": "4bit"
        },
        "finbert": {
            "path": "llm-models/finbert",
            "type": "bert",
            "task": "sentiment-analysis"
        }
    }

    def __init__(self, use_vllm: bool = True, use_daemon: bool = True):
        self.base_path = Path(__file__).parent.parent.parent
        self.use_vllm = use_vllm and VLLM_AVAILABLE
        self.use_daemon = use_daemon
        
        self.model_client = ModelClient() if use_daemon else None
        self.daemon_available = self.model_client.is_available() if self.model_client else False
        
        self.loaded_models = {}   # For transformers
        self.loaded_engines = {}  # For vLLM
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Setup HF Cache
        self._setup_hf_cache()

    def _setup_hf_cache(self):
        hf_home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
        os.environ["HF_HOME"] = hf_home
        Path(hf_home).mkdir(parents=True, exist_ok=True)

    def get_model_path(self, model_name: str) -> Path:
        if model_name not in self.MODEL_CONFIGS:
             raise ValueError(f"Unknown model: {model_name}")
        return self.base_path / self.MODEL_CONFIGS[model_name]["path"]

    def load_model(self, model_name: str, **kwargs) -> bool:
        """Load model using best available backend"""
        if self.daemon_available:
            if self.model_client.load_model(model_name):
                logger.info(f"Model {model_name} loaded via Daemon")
                return True
        
        if self.use_vllm and self.device == "cuda":
            try:
                self._load_vllm(model_name, **kwargs)
                return True
            except Exception as e:
                logger.warning(f"vLLM load failed ({e}), falling back to transformers")
        
        if TRANSFORMERS_AVAILABLE:
            self._load_transformers(model_name, **kwargs)
            return True
            
        raise RuntimeError("No suitable backend available to load model")

    def _load_vllm(self, model_name: str, **kwargs):
        if model_name in self.loaded_engines: return
        
        config = self.MODEL_CONFIGS[model_name]
        model_path = self.get_model_path(model_name)
        
        logger.info(f"Loading vLLM engine: {model_name}")
        engine = VLLM_LLM(
            model=str(model_path),
            tensor_parallel_size=kwargs.get("tensor_parallel_size", 1),
            gpu_memory_utilization=kwargs.get("gpu_memory_utilization", 0.6),
            trust_remote_code=True,
            dtype="auto"
        )
        self.loaded_engines[model_name] = {"engine": engine, "config": config}

    def _load_transformers(self, model_name: str, **kwargs):
        if model_name in self.loaded_models: return

        config = self.MODEL_CONFIGS[model_name]
        model_path = self.get_model_path(model_name)
        
        logger.info(f"Loading transformers model: {model_name}")
        
        load_kwargs = {
            "trust_remote_code": True, 
            "low_cpu_mem_usage": True,
            "device_map": "auto" if self.device == "cuda" else None
        }
        
        if self.device == "cuda":
            load_kwargs["torch_dtype"] = torch.float16
            # Quantization
            if config.get("quantization") == "8bit":
                 load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            elif config.get("quantization") == "4bit":
                 load_kwargs["quantization_config"] = BitsAndBytesConfig(
                     load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
                 )

        tokenizer = AutoTokenizer.from_pretrained(str(model_path), **load_kwargs)
        if not tokenizer.pad_token: tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs)
        
        self.loaded_models[model_name] = {
            "model": model, 
            "tokenizer": tokenizer, 
            "config": config
        }

    def generate(self, model_name: str, prompt: str, **kwargs) -> str:
        # 1. Daemon
        if self.daemon_available:
            res = self.model_client.generate(model_name, prompt, **kwargs)
            if res: return res
        
        # 2. vLLM
        if model_name in self.loaded_engines:
            engine = self.loaded_engines[model_name]["engine"]
            sampling_params = SamplingParams(
                temperature=kwargs.get("temperature", 0.7),
                max_tokens=kwargs.get("max_tokens", 512),
                stop=kwargs.get("stop", None)
            )
            outputs = engine.generate([prompt], sampling_params)
            return outputs[0].outputs[0].text
            
        # 3. Transformers
        if model_name not in self.loaded_models:
            self.load_model(model_name) # Auto-load
        
        if model_name in self.loaded_models:
            data = self.loaded_models[model_name]
            model, tokenizer = data["model"], data["tokenizer"]
            
            inputs = tokenizer(prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs, 
                    max_new_tokens=kwargs.get("max_tokens", 512),
                    temperature=kwargs.get("temperature", 0.7),
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id
                )
            text = tokenizer.decode(out[0], skip_special_tokens=True)
            # Strip prompt
            if text.startswith(prompt):
                text = text[len(prompt):]
            return text
            
        return ""

    def chat(self, model_name: str, messages: List[Dict[str, str]], **kwargs) -> str:
        prompt = self._format_chat(model_name, messages)
        return self.generate(model_name, prompt, **kwargs)

    def _format_chat(self, model_name: str, messages: List[Dict]) -> str:
        # Standard Llama2/DeepSeek format
        B_INST, E_INST = "[INST]", "[/INST]"
        B_SYS, E_SYS = "<<SYS>>\n", "\n<</SYS>>\n\n"
        
        prompt = ""
        # Extract system
        if messages[0]["role"] == "system":
            prompt = f"{B_SYS}{messages[0]['content']}{E_SYS}"
            messages = messages[1:]
            
        for msg in messages:
            if msg["role"] == "user":
                prompt += f"{B_INST} {msg['content']} {E_INST}"
            elif msg["role"] == "assistant":
                prompt += f" {msg['content']} "
        return prompt


# --- LangChain Wrapper ---

if LANGCHAIN_AVAILABLE:
    class LLMWrapper(BaseLLM):
        """LangChain wrapper for LLMService"""
        
        model_name: str = Field(default="llama2-7b-chat")
        temperature: float = Field(default=0.7)
        max_tokens: int = Field(default=2048)
        service: Any = Field(default=None)
        
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            if not self.service:
                self.service = get_llm_service()
        
        @property
        def _llm_type(self) -> str:
            return f"custom_{self.model_name}"
            
        def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs) -> str:
            return self.service.generate(
                self.model_name, 
                prompt, 
                max_tokens=self.max_tokens, 
                temperature=self.temperature, 
                stop=stop
            )
            
        def _generate(self, prompts: List[str], stop=None, **kwargs) -> LLMResult:
            gens = []
            for p in prompts:
                text = self._call(p, stop=stop, **kwargs)
                gens.append([Generation(text=text)])
            return LLMResult(generations=gens)


# --- Factory ---

_service_instance = None

def get_llm_service() -> LLMService:
    global _service_instance
    if not _service_instance:
        # Read env vars
        use_vllm = os.getenv("USE_VLLM", "true").lower() == "true"
        use_daemon = os.getenv("USE_MODEL_DAEMON", "true").lower() == "true"
        _service_instance = LLMService(use_vllm=use_vllm, use_daemon=use_daemon)
    return _service_instance
