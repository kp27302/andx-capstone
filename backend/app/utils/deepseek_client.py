"""DeepSeek R1 8B model client for trading agent"""
import requests
import os
from typing import Dict, List, Optional
from dotenv import load_dotenv

load_dotenv()

# Try to use local model first
USE_LOCAL_DEEPSEEK = os.getenv("USE_LOCAL_LLM", "true").lower() == "true"

class DeepSeekR1Client:
    """Client for DeepSeek R1 8B model - uses local model if available"""
    
    def __init__(self):
        self.use_local = USE_LOCAL_DEEPSEEK
        if self.use_local:
            try:
                from .local_llm_manager import get_local_llm_manager
                self.manager = get_local_llm_manager()
                # Load DeepSeek model
                self.manager.load_model("deepseek-r1-8b")
                self.model_name = "deepseek-r1-8b"
                print("✅ Using local DeepSeek-R1-8B model")
            except Exception as e:
                print(f"⚠️  Failed to load local DeepSeek model: {e}")
                print("   Falling back to API...")
                self.use_local = False
        
        if not self.use_local:
            self.api_key = os.getenv("DEEPSEEK_API_KEY", "")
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
        
        if self.use_local:
            # Use local model
            response_text = self.manager.generate(
                model_name=self.model_name,
                prompt=prompt,
                max_tokens=2048,
                temperature=0.7
            )
            return {"choices": [{"message": {"content": response_text}}]}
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
        """Chat interface with user level adaptation"""
        
        system_prompt = self._get_system_prompt(user_level)
        
        messages = [
            {"role": "system", "content": system_prompt}
        ] + conversation_history + [
            {"role": "user", "content": user_message}
        ]
        
        if self.use_local:
            # Use local model
            return self.manager.chat(
                model_name=self.model_name,
                messages=messages,
                max_tokens=2048,
                temperature=0.7
            )
        else:
            # Use API
            response = self._call_api(messages=messages)
            return response.get('choices', [{}])[0].get('message', {}).get('content', '')
    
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
        """Format token data for LLM consumption"""
        # Convert to TOON format for efficiency
        from .toon_encoder import TOONEncoder
        return TOONEncoder.encode(token, name=token.get('agent_name', 'data'))
    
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

