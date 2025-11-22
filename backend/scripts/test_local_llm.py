#!/usr/bin/env python3
"""Test script for local LLM models"""
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.utils.local_llm_manager import get_local_llm_manager
from app.config.llm_config import LLMConfig

def test_model_loading():
    """Test loading a model"""
    print("=" * 60)
    print("Testing Local LLM Manager")
    print("=" * 60)
    
    manager = get_local_llm_manager()
    
    print(f"\n✅ Manager initialized")
    print(f"Available models: {list(manager.available_models.keys())}")
    print(f"Device: {manager.device}")
    
    # Test loading Llama 2
    print("\n" + "=" * 60)
    print("Testing Llama 2 7B Chat")
    print("=" * 60)
    
    try:
        model_name = "llama2-7b-chat"
        if manager.available_models.get(model_name):
            print(f"\nLoading {model_name}...")
            manager.load_model(model_name)
            
            # Test generation
            prompt = "What is cryptocurrency trading?"
            print(f"\nPrompt: {prompt}")
            print("\nGenerating response...")
            
            response = manager.generate(
                model_name=model_name,
                prompt=prompt,
                max_tokens=200,
                temperature=0.7
            )
            
            print(f"\n✅ Response:\n{response}\n")
        else:
            print(f"❌ Model {model_name} not available")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    # Test chat interface
    print("\n" + "=" * 60)
    print("Testing Chat Interface")
    print("=" * 60)
    
    try:
        messages = [
            {"role": "system", "content": "You are a helpful cryptocurrency trading assistant."},
            {"role": "user", "content": "What is Bitcoin?"}
        ]
        
        print(f"\nMessages: {messages}")
        print("\nGenerating chat response...")
        
        response = manager.chat(
            model_name=model_name,
            messages=messages,
            max_tokens=200
        )
        
        print(f"\n✅ Chat Response:\n{response}\n")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_model_loading()

