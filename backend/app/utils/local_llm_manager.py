"""Local LLM Manager - Load and use local models for faster inference"""
import os
import torch
from typing import Optional, Dict, List, Any, Union
from pathlib import Path
import logging
from functools import lru_cache

# Try to import transformers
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
    print("Warning: transformers not available. Install with: pip install transformers accelerate")

# Try to import langchain
try:
    from langchain.llms.base import LLM
    from langchain.callbacks.manager import CallbackManagerForLLMRun
    from pydantic import Field
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LocalLLMManager:
    """Manager for loading and using local LLM models"""
    
    # Model configurations
    MODEL_CONFIGS = {
        "llama2-7b-chat": {
            "path": "llm-models/Llama-2-7b-chat-hf",
            "type": "llama",
            "use_case": "general_chat",
            "max_tokens": 2048,
            "temperature": 0.7,
            "quantization": "8bit"  # Use 8-bit quantization for faster inference
        },
        "deepseek-r1-8b": {
            "path": "llm-models/DeepSeek-R1-Distill-Llama-8B",
            "type": "llama",
            "use_case": "reasoning",
            "max_tokens": 4096,
            "temperature": 0.7,
            "quantization": "8bit"
        },
        "qwen2.5-32b": {
            "path": "llm-models/qwen2.5-32b-instruct/Qwen2.5-32B-Instruct",
            "type": "qwen",
            "use_case": "instruction",
            "max_tokens": 8192,
            "temperature": 0.7,
            "quantization": "4bit"  # Use 4-bit for large model
        },
        "finbert": {
            "path": "llm-models/finbert",
            "type": "bert",
            "use_case": "sentiment",
            "task": "sentiment-analysis"
        }
    }
    
    def __init__(self, base_path: Optional[str] = None):
        """Initialize the LLM manager"""
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library is required. Install with: pip install transformers accelerate")
        
        self.base_path = Path(base_path) if base_path else Path(__file__).parent.parent.parent
        self.loaded_models = {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Initializing LocalLLMManager on device: {self.device}")
        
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
            raise ValueError(f"Unknown model: {model_name}. Available: {list(self.MODEL_CONFIGS.keys())}")
        
        config = self.MODEL_CONFIGS[model_name]
        return self.base_path / config["path"]
    
    def load_model(
        self,
        model_name: str,
        use_quantization: bool = True,
        load_in_8bit: bool = True,
        load_in_4bit: bool = False
    ):
        """Load a model into memory"""
        if model_name in self.loaded_models:
            logger.info(f"Model {model_name} already loaded")
            return self.loaded_models[model_name]
        
        if model_name not in self.available_models or not self.available_models[model_name]:
            raise ValueError(f"Model {model_name} is not available")
        
        config = self.MODEL_CONFIGS[model_name]
        model_path = self.get_model_path(model_name)
        
        logger.info(f"Loading model {model_name} from {model_path}")
        
        try:
            # Configure quantization
            quantization_config = None
            if use_quantization:
                if load_in_4bit and model_name == "qwen2.5-32b":
                    quantization_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4"
                    )
                elif load_in_8bit:
                    quantization_config = BitsAndBytesConfig(
                        load_in_8bit=True
                    )
            
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                str(model_path),
                trust_remote_code=True,
                use_fast=True
            )
            
            # Set pad token if not set
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            # Load model
            model = AutoModelForCausalLM.from_pretrained(
                str(model_path),
                device_map="auto" if self.device == "cuda" else None,
                quantization_config=quantization_config,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            
            if self.device == "cpu":
                model = model.to(self.device)
            
            # Store model and tokenizer
            self.loaded_models[model_name] = {
                "model": model,
                "tokenizer": tokenizer,
                "config": config
            }
            
            logger.info(f"Successfully loaded model {model_name}")
            return self.loaded_models[model_name]
            
        except Exception as e:
            logger.error(f"Error loading model {model_name}: {e}")
            raise
    
    def generate(
        self,
        model_name: str,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: float = 0.9,
        do_sample: bool = True
    ) -> str:
        """Generate text from a prompt"""
        if model_name not in self.loaded_models:
            self.load_model(model_name)
        
        model_data = self.loaded_models[model_name]
        model = model_data["model"]
        tokenizer = model_data["tokenizer"]
        config = model_data["config"]
        
        # Use config defaults if not provided
        max_tokens = max_tokens or config.get("max_tokens", 512)
        temperature = temperature if temperature is not None else config.get("temperature", 0.7)
        
        # Tokenize input
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode output
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove input prompt from output
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt):].strip()
        
        return generated_text
    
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
        # DeepSeek uses similar format to Llama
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
    
    def get_sentiment(self, text: str) -> Dict[str, Any]:
        """Get sentiment using FinBERT"""
        if "finbert" not in self.loaded_models:
            self.load_sentiment_model()
        
        model_data = self.loaded_models["finbert"]
        pipe = model_data["pipeline"]
        
        result = pipe(text)
        return result
    
    def load_sentiment_model(self):
        """Load FinBERT sentiment model"""
        model_name = "finbert"
        if model_name not in self.available_models or not self.available_models[model_name]:
            raise ValueError("FinBERT model not available")
        
        model_path = self.get_model_path(model_name)
        logger.info(f"Loading FinBERT from {model_path}")
        
        try:
            pipe = pipeline(
                "sentiment-analysis",
                model=str(model_path),
                device=0 if self.device == "cuda" else -1
            )
            
            self.loaded_models[model_name] = {
                "pipeline": pipe,
                "config": self.MODEL_CONFIGS[model_name]
            }
            
            logger.info("FinBERT loaded successfully")
        except Exception as e:
            logger.error(f"Error loading FinBERT: {e}")
            raise
    
    def unload_model(self, model_name: str):
        """Unload a model from memory"""
        if model_name in self.loaded_models:
            del self.loaded_models[model_name]
            if self.device == "cuda":
                torch.cuda.empty_cache()
            logger.info(f"Unloaded model {model_name}")
    
    def get_recommended_model(self, use_case: str) -> str:
        """Get recommended model for a use case"""
        use_case_map = {
            "chat": "llama2-7b-chat",
            "general_chat": "llama2-7b-chat",
            "reasoning": "deepseek-r1-8b",
            "instruction": "qwen2.5-32b",
            "sentiment": "finbert",
            "trading": "deepseek-r1-8b",
            "analysis": "qwen2.5-32b"
        }
        
        return use_case_map.get(use_case, "llama2-7b-chat")


# Global instance
_local_llm_manager: Optional[LocalLLMManager] = None

def get_local_llm_manager() -> LocalLLMManager:
    """Get or create the global LocalLLMManager instance"""
    global _local_llm_manager
    if _local_llm_manager is None:
        _local_llm_manager = LocalLLMManager()
    return _local_llm_manager

