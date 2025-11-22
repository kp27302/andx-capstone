"""Agent configuration for CrewAI agents"""
import os
from dotenv import load_dotenv

load_dotenv()

# Try to use local LLM first, fallback to OpenAI if needed
USE_LOCAL_LLM = os.getenv("USE_LOCAL_LLM", "true").lower() == "true"
LLM_MODEL_NAME = os.getenv("LOCAL_LLM_MODEL", "llama2-7b-chat")  # Options: llama2-7b-chat, deepseek-r1-8b, qwen2.5-32b

if USE_LOCAL_LLM:
    try:
        from app.utils.local_llm_wrapper import LocalLLM
        print(f"🚀 Using local LLM: {LLM_MODEL_NAME}")
        llm = LocalLLM(
            model_name=LLM_MODEL_NAME,
            temperature=0.7,
            max_tokens=2048
        )
        print(f"✅ Local LLM initialized successfully")
    except Exception as e:
        print(f"⚠️  Failed to load local LLM: {e}")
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
        print("✅ Using OpenAI API")
    except Exception as e:
        print(f"⚠️  OpenAI initialization failed: {e}")
        llm = None

