"""Agent configuration for CrewAI agents"""
import os
from dotenv import load_dotenv

load_dotenv()

# Configuration
USE_LOCAL_LLM = os.getenv("USE_LOCAL_LLM", "true").lower() == "true"
USE_VLLM = os.getenv("USE_VLLM", "true").lower() == "true"
USE_MODEL_DAEMON = os.getenv("USE_MODEL_DAEMON", "true").lower() == "true"
USE_MODEL_CACHE = os.getenv("USE_MODEL_CACHE", "true").lower() == "true"

# Model selection
AGENT_LLM_MODEL = os.getenv("AGENT_LLM_MODEL", "deepseek-r1-8b")
CHAT_LLM_MODEL = os.getenv("CHAT_LLM_MODEL", "llama2-7b-chat")

llm = None
chat_llm = None

if USE_LOCAL_LLM:
    try:
        from app.services.llm_service import LLMWrapper
        
        print(f"Initializing Agent LLM: {AGENT_LLM_MODEL}")
        llm = LLMWrapper(
            model_name=AGENT_LLM_MODEL,
            max_tokens=4096,
            temperature=0.7
        )
        print("Agent LLM initialized")
        
        # Lazy load chat LLM
        LAZY_LOAD_CHAT_LLM = os.getenv("LAZY_LOAD_CHAT_LLM", "true").lower() == "true"
        
        if LAZY_LOAD_CHAT_LLM:
             # Simple lazy proxy
            class LazyChatLLM:
                def __init__(self):
                    self._llm = None
                    self.model_name = CHAT_LLM_MODEL
                
                @property
                def _impl(self):
                    if self._llm is None:
                        # Optimization: Reuse agent LLM if same model or if we want to save memory
                        # For now, just load specific model
                        print(f"Loading Chat LLM: {CHAT_LLM_MODEL}")
                        self._llm = LLMWrapper(
                            model_name=CHAT_LLM_MODEL,
                            max_tokens=512,
                            temperature=0.7
                        )
                    return self._llm

                def invoke(self, *args, **kwargs): return self._impl.invoke(*args, **kwargs)
                def __call__(self, *args, **kwargs): return self._impl(*args, **kwargs)
                
            chat_llm = LazyChatLLM()
            print("Chat LLM configured (lazy loading)")
        else:
            print(f"Initializing Chat LLM: {CHAT_LLM_MODEL}")
            chat_llm = LLMWrapper(
                model_name=CHAT_LLM_MODEL,
                max_tokens=512,
                temperature=0.7
            )
            print("Chat LLM initialized")

    except Exception as e:
        print(f"WARNING: Local LLM initialization failed: {e}")
        USE_LOCAL_LLM = False

if not USE_LOCAL_LLM:
    # Fallback to OpenAI
    from langchain_openai import ChatOpenAI
    _api_key = os.getenv("OPENAI_API_KEY")
    if not _api_key: _api_key = "sk-placeholder"
    
    try:
        print("Using OpenAI API fallback")
        llm = ChatOpenAI(
            model=os.getenv("LLM_MODEL", "gpt-4"),
            temperature=0.7,
            openai_api_key=_api_key
        )
        chat_llm = llm # Reuse for chat
    except Exception as e:
        print(f"WARNING: OpenAI initialization failed: {e}")


# User level configurations
USER_LEVELS = {
    'beginner': {
        'tone': 'simple',
        'detail_level': 'basic',
        'use_analogies': True,
        'avoid_jargon': True,
        'chart_indicators': ['sma_20', 'sma_50'],
    },
    'intermediate': {
        'tone': 'technical',
        'detail_level': 'moderate',
        'use_analogies': False,
        'avoid_jargon': False,
        'chart_indicators': ['sma_20', 'sma_50', 'rsi', 'macd', 'bb_high', 'bb_low'],
    },
    'expert': {
        'tone': 'advanced',
        'detail_level': 'comprehensive',
        'use_analogies': False,
        'avoid_jargon': False,
        'chart_indicators': ['sma_20', 'sma_50', 'sma_200', 'rsi', 'macd', 'bb_high', 'bb_low', 'atr', 'volume'],
    }
}
