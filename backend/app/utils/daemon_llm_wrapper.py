"""Daemon LLM Wrapper - Uses model daemon for inference"""
from typing import Optional, List, Dict, Any
from pydantic import Field
from app.utils.model_client import get_model_client, ModelClient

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

if LANGCHAIN_AVAILABLE:
    class DaemonLLMWrapper(BaseLLM):
        """Wrapper that uses model daemon for LLM inference"""
        
        model_name: str = Field(default="deepseek-r1-8b")
        temperature: float = Field(default=0.7)
        max_tokens: int = Field(default=2048)
        client: Optional[Any] = Field(default=None)
        
        class Config:
            arbitrary_types_allowed = True
            
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            if self.client is None:
                self.client = get_model_client()
            
            # Ensure model is loaded in daemon
            if self.client and self.client.is_available():
                status = self.client.check_model_status(self.model_name)
                if not status.get("loaded"):
                    print(f"   Loading {self.model_name} in daemon...")
                    self.client.load_model(self.model_name)
        
        @property
        def _llm_type(self) -> str:
            return f"daemon_{self.model_name}"
            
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
            
        def _call(
            self,
            prompt: str,
            stop: Optional[List[str]] = None,
            run_manager: Optional[CallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> str:
            """Call the daemon model"""
            if not self.client or not self.client.is_available():
                raise RuntimeError("Model daemon is not available")
            
            response = self.client.generate(
                model_name=self.model_name,
                prompt=prompt,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            if response is None:
                raise RuntimeError(f"Failed to generate response from daemon for {self.model_name}")
            
            return response
            
        @property
        def _identifying_params(self) -> Dict[str, Any]:
            """Return identifying parameters"""
            return {
                "model_name": self.model_name,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens
            }
else:
    class DaemonLLMWrapper:
        """Wrapper that uses model daemon for LLM inference (No LangChain)"""
        
        def __init__(
            self,
            model_name: str,
            temperature: float = 0.7,
            max_tokens: int = 2048
        ):
            self.model_name = model_name
            self.temperature = temperature
            self.max_tokens = max_tokens
            self.client = get_model_client()
            
            # Ensure model is loaded in daemon
            if self.client and self.client.is_available():
                status = self.client.check_model_status(model_name)
                if not status.get("loaded"):
                    print(f"   Loading {model_name} in daemon...")
                    self.client.load_model(model_name)
        
        def __call__(self, prompt: str, **kwargs) -> str:
            """Call the daemon model"""
            if not self.client or not self.client.is_available():
                raise RuntimeError("Model daemon is not available")
            
            response = self.client.generate(
                model_name=self.model_name,
                prompt=prompt,
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                temperature=kwargs.get("temperature", self.temperature)
            )
            
            if response is None:
                raise RuntimeError(f"Failed to generate response from daemon for {self.model_name}")
            
            return response
        
        def invoke(self, prompt: str, **kwargs) -> str:
            """Invoke method for compatibility"""
            return self(prompt, **kwargs)
        
        @property
        def _llm_type(self) -> str:
            return f"daemon_{self.model_name}"

