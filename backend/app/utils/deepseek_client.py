"""DeepSeek R1 8B model client for trading agent"""
import requests
import os
from typing import Dict, List, Optional
from dotenv import load_dotenv

load_dotenv()

# Try to use local model first
# Default to False to prefer agent_config.llm (which uses vLLM Server)
USE_LOCAL_DEEPSEEK = os.getenv("USE_LOCAL_DEEPSEEK", "false").lower() == "true"

class DeepSeekR1Client:
    """Client for DeepSeek R1 8B model - uses local model if available"""
    
    def __init__(self):
        self.use_local = USE_LOCAL_DEEPSEEK
        self.use_deepseek_model = False
        # Default to fallback (agent_config.llm) which is configured for vLLM Server
        self.fallback_to_llm = True 
        
        if self.use_local:
            try:
                from app.services.llm_service import get_llm_service
                self.service = get_llm_service()
                # Try to load DeepSeek model
                try:
                    if self.service.load_model("deepseek-r1-8b"):
                        self.model_name = "deepseek-r1-8b"
                        self.use_deepseek_model = True
                        print(" Using local DeepSeek-R1-8B model")
                    else:
                        raise RuntimeError("Failed to load model")
                except Exception as e:
                    print(f"WARNING:  Failed to load local DeepSeek model: {e}")
                    print("   Falling back to default local LLM...")
                    # Use the default LLM from agent_config instead
                    self.fallback_to_llm = True
                    self.use_deepseek_model = False
            except Exception as e:
                print(f"WARNING:  Failed to initialize LLM service: {e}")
                self.use_local = False
        
        if not self.use_local and not self.fallback_to_llm:
            # Only use API if local is disabled and we can't use fallback LLM
            self.api_key = os.getenv("DEEPSEEK_API_KEY", "")
            if not self.api_key:
                print("WARNING:  No DeepSeek API key found, falling back to default local LLM...")
                self.fallback_to_llm = True
            else:
                self.base_url = "https://api.deepseek.com/v1/chat/completions"
                self.model = "deepseek-reasoner"  # R1 model
    
    def analyze_agent_inputs(
        self,
        market_token: Dict,
        onchain_token: Dict,
        news_token: Dict,
        user_level: str = "intermediate"
    ) -> Dict:
        """Analyze inputs from all agents and generate recommendations"""
        
        # Adapt prompt based on user level
        level_prompts = {
            'beginner': 'Explain in simple terms, avoid jargon, use analogies',
            'intermediate': 'Provide technical details with explanations',
            'expert': 'Use advanced terminology, focus on nuances and edge cases'
        }
        
        prompt = f"""
        As a cryptocurrency trading analyst, analyze the following data and provide recommendations.
        User Level: {user_level}
        Tone: {level_prompts.get(user_level, level_prompts['intermediate'])}
        
        Market Data:
        {self._format_token_for_llm(market_token)}
        
        On-Chain Data:
        {self._format_token_for_llm(onchain_token)}
        
        News Sentiment:
        {self._format_token_for_llm(news_token)}
        
        Provide:
        1. Market analysis summary
        2. Trading recommendation (BUY/SELL/HOLD) with reasoning
        3. Risk assessment
        4. Key factors influencing the decision
        """
        
        if self.use_deepseek_model:
            # Use local DeepSeek model
            response_text = self.service.generate(
                model_name=self.model_name,
                prompt=prompt,
                max_tokens=2048,
                temperature=0.7
            )
            return {"choices": [{"message": {"content": response_text}}]}
        elif self.fallback_to_llm:
            # Fall back to default local LLM from agent_config
            from app.config.agent_config import llm
            if llm:
                response_text = llm.invoke(prompt)
                return {"choices": [{"message": {"content": response_text.content if hasattr(response_text, 'content') else str(response_text)}}]}
            else:
                raise RuntimeError("No LLM available for fallback")
        else:
            # Use API
            response = self._call_api(prompt)
            return response
    
    def chat(
        self,
        user_message: str,
        conversation_history: List[Dict],
        user_level: str = "intermediate"
    ) -> str:
        """
        Chat interface - redirects to Llama chat utility for general chat.
        For agent operations, use analyze_agent_inputs() instead.
        """
        # Use Llama chat utility for general chat
        from app.utils.chat_utility import get_chat_utility
        chat_util = get_chat_utility()
        
        # Format conversation history for chat utility
        context = []
        for msg in conversation_history:
            context.append({
                "role": msg.get('role', 'user'),
                "content": msg.get('content', '')
            })
        
        return chat_util.chat(user_message, context=context)
    
    def _get_system_prompt(self, user_level: str) -> str:
        """Get system prompt adapted to user level"""
        prompts = {
            'beginner': """You are a friendly cryptocurrency trading assistant for beginners. 
            Explain concepts simply, use analogies, and focus on risk management. 
            Always emphasize that trading involves risk.""",
            
            'intermediate': """You are a cryptocurrency trading analyst for intermediate traders. 
            Provide technical analysis with explanations. Balance simplicity with depth.""",
            
            'expert': """You are an advanced cryptocurrency trading strategist. 
            Use technical terminology, discuss advanced concepts, and provide nuanced analysis. 
            Assume the user understands complex trading concepts."""
        }
        return prompts.get(user_level, prompts['intermediate'])
    
    def _format_token_for_llm(self, token: Dict) -> str:
        """Format token data for LLM consumption with intelligent truncation"""
        # Create a shallow copy to avoid modifying original
        truncated = token.copy()
        
        # 1. Truncate Market Data (DataFrame usually converted to dict/list)
        if 'data' in truncated:
            data_val = truncated['data']
            # If it's a list (from to_dict('records')), keep last 5
            if isinstance(data_val, list) and len(data_val) > 5:
                truncated['data'] = data_val[-5:]
            # If it's a dict of columns (from to_dict('list') or 'series'), truncate each list
            elif isinstance(data_val, dict):
                first_key = next(iter(data_val))
                length = len(data_val[first_key]) if isinstance(data_val[first_key], list) else 0
                if length > 5:
                    truncated['data'] = {k: v[-5:] for k, v in data_val.items() if isinstance(v, list)}

        # 2. Truncate News Articles
        if 'articles' in truncated:
            articles = truncated['articles']
            if isinstance(articles, list) and len(articles) > 3:
                truncated['articles'] = articles[:3] # Keep top 3 most relevant

        # Convert to TOON format for efficiency
        from .toon_encoder import TOONEncoder
        return TOONEncoder.encode(truncated, name=truncated.get('agent_name', 'data'))
    
    def _call_api(self, prompt: str = None, messages: List = None) -> Dict:
        """Call DeepSeek API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        if messages:
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": 0.7
            }
        else:
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7
            }
        
        response = requests.post(self.base_url, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()

