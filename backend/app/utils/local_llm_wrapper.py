"""LangChain wrapper for local LLM models"""
import os
from typing import Optional, List, Dict, Any, Iterator
from pydantic import Field

# Try different langchain import paths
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

# Try to import vLLM wrapper
try:
    from .vllm_wrapper import VLLM as VLLMWrapper
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    VLLMWrapper = None

from .local_llm_manager import get_local_llm_manager, LocalLLMManager

if LANGCHAIN_AVAILABLE:
    class LocalLLM(BaseLLM):
        """LangChain-compatible wrapper for local LLM models
        
        Supports both vLLM (faster) and transformers backends.
        Automatically uses vLLM if available and USE_VLLM is enabled.
        """
        
        model_name: str = Field(default="llama2-7b-chat")
        temperature: float = Field(default=0.7)
        max_tokens: int = Field(default=2048)
        manager: Optional[LocalLLMManager] = Field(default=None)
        use_vllm: Optional[bool] = Field(default=None)  # None = auto-detect
        vllm_wrapper: Optional[Any] = Field(default=None)
        
        class Config:
            arbitrary_types_allowed = True
        
        def __init__(self, **kwargs):
            # Check if vLLM should be used
            use_vllm = kwargs.pop("use_vllm", None)
            if use_vllm is None:
                use_vllm = os.getenv("USE_VLLM", "true").lower() == "true"
            
            super().__init__(**kwargs)
            
            # Try vLLM first if available and enabled
            if use_vllm and VLLM_AVAILABLE:
                try:
                    self.vllm_wrapper = VLLMWrapper(
                        model_name=self.model_name,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        use_async=False
                    )
                    print(f" Using vLLM backend for {self.model_name}")
                    return
                except Exception as e:
                    print(f"WARNING:  vLLM initialization failed: {e}, falling back to transformers")
            
            # Fallback to transformers
            if self.manager is None:
                self.manager = get_local_llm_manager()
            
            # Load model if not already loaded
            if self.model_name not in self.manager.loaded_models:
                self.manager.load_model(self.model_name)
        
        @property
        def _llm_type(self) -> str:
            return f"local_{self.model_name}"
        
        def _call(
            self,
            prompt: str,
            stop: Optional[List[str]] = None,
            run_manager: Optional[CallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> str:
            """Call the local LLM (vLLM or transformers)"""
            # Use vLLM if available
            if self.vllm_wrapper is not None:
                return self.vllm_wrapper._call(prompt, stop=stop, run_manager=run_manager, **kwargs)
            
            # Fallback to transformers
            return self.manager.generate(
                model_name=self.model_name,
                prompt=prompt,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                **kwargs
            )
        
        def _generate(
            self,
            prompts: List[str],
            stop: Optional[List[str]] = None,
            run_manager: Optional[CallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> Any:
            """Generate method required by LangChain"""
            from langchain_core.outputs import LLMResult, Generation
            
            generations = []
            for prompt in prompts:
                text = self._call(prompt, stop=stop, run_manager=run_manager, **kwargs)
                generations.append([Generation(text=text)])
            
            return LLMResult(generations=generations)
        
        @property
        def _identifying_params(self) -> Dict[str, Any]:
            """Return identifying parameters"""
            return {
                "model_name": self.model_name,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens
            }
else:
    # Fallback: Simple wrapper without LangChain
    class LocalLLM:
        """Simple wrapper for local LLM models (LangChain not available)
        
        Supports both vLLM (faster) and transformers backends.
        """
        
        def __init__(
            self,
            model_name: str = "llama2-7b-chat",
            temperature: float = 0.7,
            max_tokens: int = 2048,
            use_vllm: Optional[bool] = None
        ):
            self.model_name = model_name
            self.temperature = temperature
            self.max_tokens = max_tokens
            self.vllm_wrapper = None
            
            # Check if vLLM should be used
            if use_vllm is None:
                use_vllm = os.getenv("USE_VLLM", "true").lower() == "true"
            
            # Try vLLM first if available and enabled
            if use_vllm and VLLM_AVAILABLE:
                try:
                    self.vllm_wrapper = VLLMWrapper(
                        model_name=self.model_name,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        use_async=False
                    )
                    print(f" Using vLLM backend for {self.model_name}")
                    return
                except Exception as e:
                    print(f"WARNING:  vLLM initialization failed: {e}, falling back to transformers")
            
            # Fallback to transformers
            self.manager = get_local_llm_manager()
            
            # Load model if not already loaded
            # Use appropriate quantization based on model
            if self.model_name not in self.manager.loaded_models:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # Determine quantization based on model
                if self.model_name == "deepseek-r1-8b":
                    # Use 4-bit quantization for agent LLM (faster, less memory)
                    self.manager.load_model(
                        self.model_name,
                        use_quantization=True,
                        load_in_8bit=False,
                        load_in_4bit=True,
                        use_cache=True
                    )
                elif self.model_name == "llama2-7b-chat":
                    # Use 8-bit quantization for chat LLM (better quality)
                    self.manager.load_model(
                        self.model_name,
                        use_quantization=True,
                        load_in_8bit=True,
                        load_in_4bit=False,
                        use_cache=True
                    )
                else:
                    self.manager.load_model(
                        self.model_name,
                        use_cache=True
                    )
        
        def __call__(self, prompt: str, **kwargs) -> str:
            """Call the local LLM (vLLM or transformers)"""
            # Use vLLM if available
            if self.vllm_wrapper is not None:
                return self.vllm_wrapper(prompt, **kwargs)
            
            # Fallback to transformers
            return self.manager.generate(
                model_name=self.model_name,
                prompt=prompt,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                **kwargs
            )
        
        def invoke(self, prompt: str, **kwargs) -> str:
            """Invoke method for compatibility"""
            return self(prompt, **kwargs)

