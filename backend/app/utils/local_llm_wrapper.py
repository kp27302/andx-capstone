"""LangChain wrapper for local LLM models"""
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

from .local_llm_manager import get_local_llm_manager, LocalLLMManager

if LANGCHAIN_AVAILABLE:
    class LocalLLM(BaseLLM):
        """LangChain-compatible wrapper for local LLM models"""
        
        model_name: str = Field(default="llama2-7b-chat")
        temperature: float = Field(default=0.7)
        max_tokens: int = Field(default=2048)
        manager: Optional[LocalLLMManager] = Field(default=None)
        
        class Config:
            arbitrary_types_allowed = True
        
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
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
            """Call the local LLM"""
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
        """Simple wrapper for local LLM models (LangChain not available)"""
        
        def __init__(self, model_name: str = "llama2-7b-chat", temperature: float = 0.7, max_tokens: int = 2048):
            self.model_name = model_name
            self.temperature = temperature
            self.max_tokens = max_tokens
            self.manager = get_local_llm_manager()
            
            # Load model if not already loaded
            if self.model_name not in self.manager.loaded_models:
                self.manager.load_model(self.model_name)
        
        def __call__(self, prompt: str, **kwargs) -> str:
            """Call the local LLM"""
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

