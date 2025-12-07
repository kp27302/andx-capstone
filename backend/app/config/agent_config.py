"""Agent configuration for CrewAI agents"""
import os
from dotenv import load_dotenv

load_dotenv()

# Configuration
USE_LOCAL_LLM = os.getenv("USE_LOCAL_LLM", "true").lower() == "true"
USE_VLLM = os.getenv("USE_VLLM", "true").lower() == "true"  # Use vLLM for faster inference
USE_MODEL_DAEMON = os.getenv("USE_MODEL_DAEMON", "true").lower() == "true"  # Use model daemon for pre-loaded models
USE_MODEL_CACHE = os.getenv("USE_MODEL_CACHE", "true").lower() == "true"  # Use model caching

# Model selection
# - DeepSeek for agent operations (reasoning, analysis, tasks)
# - Llama for general chat utility
AGENT_LLM_MODEL = os.getenv("AGENT_LLM_MODEL", "deepseek-r1-8b")  # For agent operations
CHAT_LLM_MODEL = os.getenv("CHAT_LLM_MODEL", "llama2-7b-chat")  # For general chat

# Agent LLM (used by CrewAI agents) - DeepSeek for reasoning
llm = None

# Chat LLM (used for general chat) - Llama for chat
chat_llm = None

# Initialize Agent LLM (DeepSeek) - Priority: Model Daemon (vLLM Server) > vLLM (Direct) > Local LLM > OpenAI API
# Try model daemon first for fastest startup
agent_daemon_success = False
if USE_LOCAL_LLM and USE_MODEL_DAEMON:
    try:
        from langchain_openai import ChatOpenAI
        import requests
        
        # Check if vLLM server is running
        try:
            print("Checking vLLM server status at http://127.0.0.1:8001/v1/models...")
            response = requests.get("http://127.0.0.1:8001/v1/models", timeout=10)
            if response.status_code == 200:
                print(f"Using vLLM OpenAI server for agent operations: {AGENT_LLM_MODEL}")
                
                # Set environment variables for LiteLLM to use custom vLLM endpoint
                import os
                os.environ["OPENAI_API_BASE"] = "http://127.0.0.1:8001/v1"
                os.environ["OPENAI_API_KEY"] = "sk-dummy-key-for-vllm" # Dummy key to satisfy validation
                
                llm = ChatOpenAI(
                    model=AGENT_LLM_MODEL,  # vLLM expects exact model name
                    base_url="http://127.0.0.1:8001/v1",
                    api_key="sk-dummy-key-for-vllm",
                    temperature=0.7,
                    max_tokens=512  # Reduced to fit within 4096 context window
                )
                print(f"Agent LLM (vLLM Server) initialized successfully")
                agent_daemon_success = True
            else:
                print("WARNING: vLLM server returned non-200 status")
        except Exception as e:
            print(f"WARNING: vLLM server not reachable: {e}")
            print("   Make sure to run 'bash start_daemon.sh'")
            
    except Exception as e:
        print(f"WARNING: Failed to connect to vLLM server: {e}")
        print("   Falling back to direct loading...")

# Try vLLM if daemon not available
agent_vllm_success = False
if USE_LOCAL_LLM and not agent_daemon_success and USE_VLLM:
    import signal
    import threading
    
    def load_vllm_with_timeout():
        """Load vLLM with timeout to prevent blocking"""
        global llm, agent_vllm_success
        try:
            from app.utils.vllm_wrapper import VLLM
            print(f"Using vLLM for agent operations: {AGENT_LLM_MODEL}")
            llm = VLLM(
                model_name=AGENT_LLM_MODEL,
                temperature=0.7,
                max_tokens=4096,
                use_async=False
            )
            print(f"Agent LLM (vLLM) initialized successfully")
            agent_vllm_success = True
        except Exception as e:
            print(f"WARNING: Failed to load vLLM for agents: {e}")
            print("   Falling back to local LLM (transformers)...")
    
    # Try vLLM with 30 second timeout (vLLM needs more time to initialize)
    vllm_thread = threading.Thread(target=load_vllm_with_timeout, daemon=True)
    vllm_thread.start()
    vllm_thread.join(timeout=30)  # Wait max 30 seconds for vLLM initialization
    
    if not agent_vllm_success:
        if vllm_thread.is_alive():
            print("WARNING: vLLM initialization taking too long (>30s), skipping to transformers...")
        # Proceed with transformers fallback

if USE_LOCAL_LLM and not agent_daemon_success and not agent_vllm_success:
    try:
        from app.utils.local_llm_wrapper import LocalLLM
        # Use 4-bit quantization for agent LLM (faster loading, less memory)
        agent_quantization = os.getenv("AGENT_LLM_QUANTIZATION", "4bit")
        use_4bit = agent_quantization == "4bit"
        use_8bit = agent_quantization == "8bit"
        
        print(f"Using local LLM for agent operations: {AGENT_LLM_MODEL}")
        print(f"   Quantization: {agent_quantization}")
        llm = LocalLLM(
            model_name=AGENT_LLM_MODEL,
            temperature=0.7,
            max_tokens=4096,
            use_vllm=False  # Skip vLLM since it already failed
        )
        # Force 4-bit quantization for agent LLM
        if use_4bit and hasattr(llm, 'manager'):
            # Reload with 4-bit if not already quantized
            if llm.manager and AGENT_LLM_MODEL in llm.manager.loaded_models:
                # Check if already using 4-bit
                pass  # Already loaded, will use existing
        print(f"Agent LLM initialized successfully")
    except Exception as e:
        print(f"WARNING: Failed to load local LLM for agents: {e}")
        print("   Falling back to OpenAI API...")
        USE_LOCAL_LLM = False

if not USE_LOCAL_LLM:
    # Fallback to OpenAI
    from langchain_openai import ChatOpenAI
    _api_key = os.getenv("OPENAI_API_KEY")
    if not _api_key:
        _api_key = "sk-placeholder-key-for-startup"
    
    try:
        llm = ChatOpenAI(
            model=os.getenv("LLM_MODEL", "gpt-4"),
            temperature=0.7,
            openai_api_key=_api_key if _api_key and _api_key != "sk-placeholder-key-for-startup" else None
        )
        print("Using OpenAI API for agent operations")
    except Exception as e:
        print(f"WARNING: OpenAI initialization failed: {e}")
        llm = None

# Initialize Chat LLM (Llama) - for general chat utility
# Try vLLM Server (8001) first for maximum speed, then Model Daemon (8002)
chat_daemon_success = False

# 1. Try vLLM Server (8001) - Reuse the high-speed agent model for chat
if USE_LOCAL_LLM and USE_MODEL_DAEMON and not chat_daemon_success:
    try:
        import requests
        from langchain_openai import ChatOpenAI
        
        # Check vLLM server
        print("Checking vLLM server status for chat...")
        response = requests.get("http://127.0.0.1:8001/v1/models", timeout=10)
        if response.status_code == 200:
            print(f"Using vLLM server (8001) for general chat (Fastest)")
            chat_llm = ChatOpenAI(
                model=AGENT_LLM_MODEL,  # vLLM expects exact model name
                base_url="http://127.0.0.1:8001/v1",
                api_key="sk-dummy-key-for-vllm",
                temperature=0.7,
                max_tokens=1024
            )
            print(f"Chat LLM (vLLM Server) initialized successfully")
            chat_daemon_success = True
    except Exception as e:
        print(f"Note: vLLM server not available for chat: {e}")

# 2. Try Model Daemon (8002) if vLLM not used
if USE_LOCAL_LLM and USE_MODEL_DAEMON and not chat_daemon_success:
    try:
        from langchain_openai import ChatOpenAI
        import requests
        
        # Check if daemon is running
        try:
            response = requests.get("http://localhost:8002/v1/models", timeout=2)
            if response.status_code == 200:
                print(f"Using model daemon (8002) for general chat: {CHAT_LLM_MODEL}")
                
                chat_llm = ChatOpenAI(
                    model=CHAT_LLM_MODEL,
                    base_url="http://localhost:8002/v1",
                    api_key="EMPTY",
                    temperature=0.7,
                    max_tokens=512
                )
                print(f"Chat LLM (daemon) initialized successfully")
                chat_daemon_success = True
            else:
                print("WARNING: Model daemon not available for chat")
        except Exception:
            pass
    except Exception as e:
        print(f"WARNING: Failed to connect to model daemon for chat: {e}")

chat_vllm_success = False
# Skip vLLM for chat LLM to speed up startup - transformers is faster to load
USE_VLLM_FOR_CHAT = False  # Disable local vLLM loading since we try server first

if USE_LOCAL_LLM and not chat_daemon_success and USE_VLLM and USE_VLLM_FOR_CHAT:
    try:
        from app.utils.vllm_wrapper import VLLM
        print(f"Using vLLM for general chat: {CHAT_LLM_MODEL}")
        chat_llm = VLLM(
            model_name=CHAT_LLM_MODEL,
            temperature=0.7,
            max_tokens=512,  # Reduced for faster responses
            use_async=False
        )
        print(f"Chat LLM (vLLM) initialized successfully")
        chat_vllm_success = True
    except Exception as e:
        print(f"WARNING: Failed to load vLLM for chat: {e}")
        print("   Falling back to local LLM (transformers)...")

# Lazy load chat LLM to speed up server startup
# Load on first use instead of at startup
LAZY_LOAD_CHAT_LLM = os.getenv("LAZY_LOAD_CHAT_LLM", "true").lower() == "true"

if USE_LOCAL_LLM and not chat_daemon_success and not chat_vllm_success:
    if LAZY_LOAD_CHAT_LLM:
        # Create lazy loader - model loads on first use
        print(f"Chat LLM ({CHAT_LLM_MODEL}) will load on first use (lazy loading)")
        print(f"   Path: llm-models/Llama-2-7b-chat-hf")
        
        class LazyChatLLM:
            """Lazy loader for chat LLM"""
            def __init__(self):
                self._llm = None
                self.model_name = CHAT_LLM_MODEL
            
            def _load(self):
                if self._llm is None:
                    # OPTIMIZATION: If agent LLM is already loaded (especially vLLM), reuse it!
                    # This prevents OOM errors when trying to load a second model
                    global llm
                    if llm is not None:
                        print(f"   Reusing Agent LLM ({getattr(llm, 'model_name', 'unknown')}) for chat to save memory")
                        self._llm = llm
                        print(f"DEBUG: LazyChatLLM loaded reusing Agent LLM: {type(self._llm)}")
                        return self._llm

                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        from app.utils.local_llm_wrapper import LocalLLM
                        print(f"   Loading chat LLM ({CHAT_LLM_MODEL})...")
                        self._llm = LocalLLM(
                            model_name=CHAT_LLM_MODEL,
                            temperature=0.7,
                            max_tokens=512,
                            use_vllm=False
                        )
                        print(f"   Chat LLM loaded")
                    except Exception as e:
                        print(f"   ERROR: Failed: {e}, using agent LLM")
                        self._llm = llm
                        print(f"DEBUG: LazyChatLLM loaded reusing Agent LLM (fallback): {type(self._llm)}")
                return self._llm
            
            def __call__(self, prompt, **kwargs):
                return self._load()(prompt, **kwargs)
            
            def invoke(self, prompt, **kwargs):
                llm = self._load()
                if hasattr(llm, 'invoke'):
                    return llm.invoke(prompt, **kwargs)
                return llm(prompt, **kwargs)
            
            @property
            def _llm_type(self):
                if self._llm:
                    return getattr(self._llm, '_llm_type', 'unknown')
                return f"lazy_{CHAT_LLM_MODEL}"
        
        chat_llm = LazyChatLLM()
    else:
        # Load immediately
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            from app.utils.local_llm_wrapper import LocalLLM
            print(f"Loading chat LLM: {CHAT_LLM_MODEL}")
            chat_llm = LocalLLM(
                model_name=CHAT_LLM_MODEL,
                temperature=0.7,
                max_tokens=512,
                use_vllm=False
            )
            print(f"Chat LLM initialized")
        except Exception as e:
            print(f"ERROR: Failed to load chat LLM: {e}")
            chat_llm = None

# NO OpenAI fallback for chat LLM - use agent LLM as fallback if chat LLM fails
if chat_llm is None:
    print(f"WARNING: Chat LLM ({CHAT_LLM_MODEL}) failed to load.")
    print(f"   Model path: llm-models/Llama-2-7b-chat-hf")
    print(f"   Using agent LLM for chat (no OpenAI fallback)")
    chat_llm = llm  # Use agent LLM as fallback, but still no OpenAI
    if chat_llm:
        print(f"Using agent LLM ({getattr(llm, 'model_name', 'unknown')}) for chat")
    else:
        print(f"CRITICAL: Both chat and agent LLMs failed to load!")
        print(f"   Server will start but chat functionality will be limited.")

