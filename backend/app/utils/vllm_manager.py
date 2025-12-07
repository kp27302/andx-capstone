"""vLLM Manager - High-performance LLM inference using vLLM"""
import os
import asyncio
from typing import Optional, Dict, List, Any, Union
from pathlib import Path
import logging

# Set HuggingFace cache directories to writable locations before importing vLLM
# This prevents permission errors when vLLM tries to create cache directories
# Set HuggingFace cache directories to writable locations before importing vLLM
# This prevents permission errors when vLLM tries to create cache directories
hf_home = os.environ.get("HF_HOME", "")
if not hf_home or not os.access(hf_home, os.W_OK) or not os.path.exists(hf_home):
    # If path doesn't exist, check if parent is writable
    if not os.path.exists(hf_home) and os.access(os.path.dirname(hf_home), os.W_OK):
        pass # Path doesn't exist but we can create it
    else:
        os.environ["HF_HOME"] = str(Path.home() / ".cache" / "huggingface")

hf_modules = os.environ.get("HF_MODULES_CACHE", "")
if not hf_modules or not os.access(hf_modules, os.W_OK) or not os.path.exists(hf_modules):
     # If path doesn't exist, check if parent is writable
    if not os.path.exists(hf_modules) and os.access(os.path.dirname(hf_modules), os.W_OK):
        pass
    else:
        os.environ["HF_MODULES_CACHE"] = str(Path.home() / ".cache" / "huggingface" / "modules")

# Ensure directories exist
Path(os.environ["HF_HOME"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["HF_MODULES_CACHE"]).mkdir(parents=True, exist_ok=True)

# Try to import vLLM
try:
    from vllm import LLM, SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    print("Warning: vLLM not available. Install with: pip install vllm")

# Try to import langchain
try:
    from langchain_core.language_models.llms import BaseLLM
    from langchain_core.callbacks.manager import CallbackManagerForLLMRun
    LANGCHAIN_AVAILABLE = True
except ImportError:
    try:
        from langchain.llms.base import LLM as BaseLLM
        from langchain.callbacks.manager import CallbackManagerForLLMRun
        LANGCHAIN_AVAILABLE = True
    except ImportError:
        LANGCHAIN_AVAILABLE = False
        BaseLLM = object
        CallbackManagerForLLMRun = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VLLMManager:
    """Manager for vLLM-based high-performance inference"""
    
    # Model configurations with vLLM-optimized settings
    MODEL_CONFIGS = {
        "llama2-7b-chat": {
            "path": "llm-models/Llama-2-7b-chat-hf",
            "type": "llama",
            "use_case": "general_chat",
            "max_tokens": 2048,
            "temperature": 0.7,
            "tensor_parallel_size": 1,  # Adjust based on GPU count
            "gpu_memory_utilization": 0.4,  # Increased to allow more memory for KV cache
            "max_model_len": 2048  # Reduced to save memory
        },
        "deepseek-r1-8b": {
            "path": "llm-models/DeepSeek-R1-Distill-Llama-8B",
            "type": "llama",
            "use_case": "reasoning",
            "max_tokens": 4096,
            "temperature": 0.7,
            "tensor_parallel_size": 1,
            "gpu_memory_utilization": 0.7,  # Increased for single model hosting
            "max_model_len": 4096  # Reduced to save memory
        },
        "qwen2.5-32b": {
            "path": "llm-models/qwen2.5-32b-instruct/Qwen2.5-32B-Instruct",
            "type": "qwen",
            "use_case": "instruction",
            "max_tokens": 8192,
            "temperature": 0.7,
            "tensor_parallel_size": 2,  # May need multiple GPUs for 32B model
            "gpu_memory_utilization": 0.95,
            "max_model_len": 16384
        }
    }
    
    def __init__(self, base_path: Optional[str] = None, use_async: bool = False):
        """Initialize the vLLM manager"""
        if not VLLM_AVAILABLE:
            raise ImportError(
                "vLLM library is required. Install with: pip install vllm"
            )
        
        self.base_path = Path(base_path) if base_path else Path(__file__).parent.parent.parent
        self.loaded_engines = {}
        self.use_async = use_async
        logger.info(f"Initializing VLLMManager (async={use_async})")
        
        # Check available models
        self.available_models = self._check_available_models()
        logger.info(f"Available models: {list(self.available_models.keys())}")
    
    def _check_available_models(self) -> Dict[str, bool]:
        """Check which models are actually available on disk"""
        available = {}
        for name, config in self.MODEL_CONFIGS.items():
            model_path = self.base_path / config["path"]
            if model_path.exists() and (model_path / "config.json").exists():
                available[name] = True
            else:
                available[name] = False
                logger.warning(f"Model {name} not found at {model_path}")
        return available
    
    def get_model_path(self, model_name: str) -> Path:
        """Get the full path to a model"""
        if model_name not in self.MODEL_CONFIGS:
            raise ValueError(
                f"Unknown model: {model_name}. Available: {list(self.MODEL_CONFIGS.keys())}"
            )
        
        config = self.MODEL_CONFIGS[model_name]
        return self.base_path / config["path"]
    
    def load_engine(
        self,
        model_name: str,
        tensor_parallel_size: Optional[int] = None,
        gpu_memory_utilization: Optional[float] = None,
        max_model_len: Optional[int] = None,
        trust_remote_code: bool = True
    ):
        """Load a model using vLLM engine"""
        if model_name in self.loaded_engines:
            logger.info(f"Engine {model_name} already loaded")
            return self.loaded_engines[model_name]
        
        if model_name not in self.available_models or not self.available_models[model_name]:
            raise ValueError(f"Model {model_name} is not available")
        
        config = self.MODEL_CONFIGS[model_name]
        model_path = self.get_model_path(model_name)
        
        logger.info(f"Loading vLLM engine for {model_name} from {model_path}")
        
        try:
            # Use config defaults if not provided
            tensor_parallel_size = tensor_parallel_size or config.get("tensor_parallel_size", 1)
            gpu_memory_utilization = gpu_memory_utilization or config.get("gpu_memory_utilization", 0.9)
            max_model_len = max_model_len or config.get("max_model_len", 4096)
            
            if self.use_async:
                # Use AsyncLLMEngine for async inference
                engine_args = AsyncEngineArgs(
                    model=str(model_path),
                    tensor_parallel_size=tensor_parallel_size,
                    gpu_memory_utilization=gpu_memory_utilization,
                    max_model_len=max_model_len,
                    trust_remote_code=trust_remote_code,
                    dtype="auto",
                    enable_chunked_prefill=True  # Enable chunked prefill to reduce memory usage
                )
                engine = AsyncLLMEngine.from_engine_args(engine_args)
            else:
                # Use synchronous LLM for simpler usage
                engine = LLM(
                    model=str(model_path),
                    tensor_parallel_size=tensor_parallel_size,
                    gpu_memory_utilization=gpu_memory_utilization,
                    max_model_len=max_model_len,
                    trust_remote_code=trust_remote_code,
                    dtype="auto",
                    enable_chunked_prefill=True  # Enable chunked prefill to reduce memory usage
                )
            
            self.loaded_engines[model_name] = {
                "engine": engine,
                "config": config
            }
            
            logger.info(f"Successfully loaded vLLM engine for {model_name}")
            return self.loaded_engines[model_name]
            
        except Exception as e:
            logger.error(f"Error loading vLLM engine for {model_name}: {e}")
            raise
    
    def generate(
        self,
        model_name: str,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: float = 0.9,
        stop: Optional[List[str]] = None
    ) -> str:
        """Generate text from a prompt using vLLM"""
        if model_name not in self.loaded_engines:
            self.load_engine(model_name)
        
        engine_data = self.loaded_engines[model_name]
        engine = engine_data["engine"]
        config = engine_data["config"]
        
        # Use config defaults if not provided
        max_tokens = max_tokens or config.get("max_tokens", 512)
        temperature = temperature if temperature is not None else config.get("temperature", 0.7)
        
        # Create sampling parameters
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop
        )
        
        # Generate
        if self.use_async:
            # For async, we need to run in event loop
            return asyncio.run(self._async_generate(engine, prompt, sampling_params))
        else:
            outputs = engine.generate([prompt], sampling_params)
            return outputs[0].outputs[0].text
    
    async def _async_generate(
        self,
        engine: AsyncLLMEngine,
        prompt: str,
        sampling_params: SamplingParams
    ) -> str:
        """Async generation helper"""
        import uuid
        request_id = str(uuid.uuid4())
        
        # Generate using async engine
        async for request_output in engine.generate(prompt, sampling_params, request_id):
            if request_output.finished:
                return request_output.outputs[0].text
        
        return ""
    
    async def generate_async(
        self,
        model_name: str,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: float = 0.9,
        stop: Optional[List[str]] = None
    ) -> str:
        """Async generation method"""
        if model_name not in self.loaded_engines:
            self.load_engine(model_name)
        
        engine_data = self.loaded_engines[model_name]
        engine = engine_data["engine"]
        config = engine_data["config"]
        
        # Use config defaults if not provided
        max_tokens = max_tokens or config.get("max_tokens", 512)
        temperature = temperature if temperature is not None else config.get("temperature", 0.7)
        
        # Create sampling parameters
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop
        )
        
        if not isinstance(engine, AsyncLLMEngine):
            raise ValueError("Async generation requires AsyncLLMEngine. Initialize with use_async=True")
        
        return await self._async_generate(engine, prompt, sampling_params)
    
    def chat(
        self,
        model_name: str,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None
    ) -> str:
        """Chat interface with message history"""
        # Format messages into prompt
        if model_name.startswith("llama2"):
            prompt = self._format_llama2_chat(messages)
        elif model_name.startswith("deepseek"):
            prompt = self._format_deepseek_chat(messages)
        elif model_name.startswith("qwen"):
            prompt = self._format_qwen_chat(messages)
        else:
            # Default: simple concatenation
            prompt = "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])
        
        return self.generate(model_name, prompt, max_tokens, temperature)
    
    def _format_llama2_chat(self, messages: List[Dict[str, str]]) -> str:
        """Format messages for Llama 2 chat format"""
        B_INST, E_INST = "[INST]", "[/INST]"
        B_SYS, E_SYS = "<<SYS>>\n", "\n<</SYS>>\n\n"
        
        prompt = ""
        if messages[0]["role"] == "system":
            prompt = f"{B_SYS}{messages[0]['content']}{E_SYS}"
            messages = messages[1:]
        
        for i, msg in enumerate(messages):
            if msg["role"] == "user":
                prompt += f"{B_INST} {msg['content']} {E_INST}"
            elif msg["role"] == "assistant":
                prompt += f" {msg['content']} "
        
        return prompt
    
    def _format_deepseek_chat(self, messages: List[Dict[str, str]]) -> str:
        """Format messages for DeepSeek chat format"""
        return self._format_llama2_chat(messages)
    
    def _format_qwen_chat(self, messages: List[Dict[str, str]]) -> str:
        """Format messages for Qwen chat format"""
        prompt = ""
        for msg in messages:
            if msg["role"] == "system":
                prompt += f"<|im_start|>system\n{msg['content']}<|im_end|>\n"
            elif msg["role"] == "user":
                prompt += f"<|im_start|>user\n{msg['content']}<|im_end|>\n"
            elif msg["role"] == "assistant":
                prompt += f"<|im_start|>assistant\n{msg['content']}<|im_end|>\n"
        
        prompt += "<|im_start|>assistant\n"
        return prompt
    
    def unload_engine(self, model_name: str):
        """Unload an engine from memory"""
        if model_name in self.loaded_engines:
            del self.loaded_engines[model_name]
            logger.info(f"Unloaded engine {model_name}")


# Global instance
_vllm_manager: Optional[VLLMManager] = None


def get_vllm_manager(use_async: bool = False) -> VLLMManager:
    """Get or create the global VLLMManager instance"""
    global _vllm_manager
    if _vllm_manager is None:
        _vllm_manager = VLLMManager(use_async=use_async)
    return _vllm_manager

