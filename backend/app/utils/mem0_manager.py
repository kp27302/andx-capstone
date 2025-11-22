"""Mem0 memory management for agent context"""
from mem0 import Memory
import os
from dotenv import load_dotenv
from typing import List, Dict, Optional

load_dotenv()

class Mem0Manager:
    """Manages memory and context across agents using Mem0"""
    
    def __init__(self):
        try:
            mem0_api_key = os.getenv("MEM0_API_KEY")
            if mem0_api_key:
                # Ensure API key is set in environment for Mem0
                os.environ["MEM0_API_KEY"] = mem0_api_key
                print("✅ Mem0 API key found")
            else:
                print("⚠️ MEM0_API_KEY not found in environment variables")
            
            config = {
                "vector_store": {
                    "provider": "chroma",
                    "config": {
                        "collection_name": "crypto_trading_memory",
                        "path": "./data/memory"
                    }
                },
                "llm": {
                    "provider": "openai",
                    "config": {
                        "model": os.getenv("LLM_MODEL", "gpt-4"),
                        "temperature": 0.7,
                        "api_key": os.getenv("OPENAI_API_KEY")
                    }
                }
            }
            
            # Initialize Memory (API key is read from environment)
            self.memory = Memory.from_config(config)
            print("✅ Mem0 memory initialized")
        except Exception as e:
            print(f"⚠️ Error initializing Mem0: {e}")
            self.memory = None
    
    def store_memory(self, agent_name: str, content: str, metadata: Dict = None) -> Optional[Dict]:
        """Store agent memory"""
        if not self.memory:
            return None
        
        try:
            return self.memory.add(
                messages=[{"role": "user", "content": content}],
                user_id=agent_name,
                metadata=metadata or {}
            )
        except Exception as e:
            print(f"⚠️ Error storing memory: {e}")
            return None
    
    def retrieve_memory(self, agent_name: str, query: str, limit: int = 5) -> List[Dict]:
        """Retrieve relevant memories for an agent"""
        if not self.memory:
            return []
        
        try:
            return self.memory.search(
                query=query,
                user_id=agent_name,
                limit=limit
            )
        except Exception as e:
            print(f"⚠️ Error retrieving memory: {e}")
            return []
    
    def get_all_memories(self, agent_name: str) -> List[Dict]:
        """Get all memories for an agent"""
        if not self.memory:
            return []
        
        try:
            return self.memory.get_all(user_id=agent_name)
        except Exception as e:
            print(f"⚠️ Error getting all memories: {e}")
            return []
    
    def update_memory(self, memory_id: str, content: str) -> Optional[Dict]:
        """Update existing memory"""
        if not self.memory:
            return None
        
        try:
            return self.memory.update(memory_id=memory_id, content=content)
        except Exception as e:
            print(f"⚠️ Error updating memory: {e}")
            return None

