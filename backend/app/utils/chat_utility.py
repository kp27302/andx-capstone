"""General Chat Utility using Llama for conversational interactions"""
from typing import Optional, List, Dict
import re
from app.config.agent_config import chat_llm


class ChatUtility:
    """General chat utility using Llama model for conversational interactions"""
    
    def __init__(self, llm=None):
        """
        Initialize chat utility
        
        Args:
            llm: LLM instance (defaults to chat_llm from agent_config)
        """
        self.llm = llm or chat_llm
        if self.llm is None:
            raise ValueError("Chat LLM not available. Please check configuration.")
        print(f"DEBUG: ChatUtility initialized with LLM: {type(self.llm)}")
        if hasattr(self.llm, 'model_name'):
            print(f"DEBUG: LLM model_name: {self.llm.model_name}")
    
    def chat(self, message: str, context: Optional[List[Dict]] = None, user_level: str = "intermediate") -> str:
        """
        General chat interaction
        
        Args:
            message: User message
            context: Optional conversation history [{"role": "user", "content": "..."}, ...]
            user_level: User knowledge level (beginner, intermediate, advanced)
        
        Returns:
            Response text
        """
        if context is None:
            context = []
        elif isinstance(context, str):
            # If string context is passed, ignore it or wrap it if it's meaningful (but usually it's just history id)
            context = []
        
        # Format messages for chat
        messages = context + [{"role": "user", "content": message}]
        
        # Select system prompt based on user level
        if user_level == "beginner":
            system_prompt_text = "You are a helpful crypto assistant. Explain concepts simply using analogies. Avoid jargon. Answer directly and concisely."
        elif user_level == "advanced":
            system_prompt_text = "You are a helpful crypto assistant. Be highly technical and concise. Focus on metrics and data. Assume deep knowledge."
        else: # intermediate
            system_prompt_text = "You are a helpful crypto assistant. Use standard crypto terminology. Be concise and direct."
            
        # Append the mandatory instruction
        system_prompt_text += " Answer directly and concisely."
        
        try:
            # OPTION 1: Use vLLM Manager directly with prompt engineering to FORCE answer
            if hasattr(self.llm, 'manager') and hasattr(self.llm.manager, 'generate'):
                # Construct messages list
                chat_messages = [{"role": "system", "content": system_prompt_text}] + messages
                
                # Format prompt manually based on model type
                prompt = ""
                model_name = getattr(self.llm, 'model_name', '')
                if isinstance(model_name, str) and model_name.startswith("deepseek"):
                    # DeepSeek-R1-Distill-Llama often responds better to Llama-2 chat format
                    # Use [INST] tags to clearly separate instruction/user input from response
                    prompt = f"[INST] {system_prompt_text}\n\n{messages[-1]['content']} [/INST] Answer:"
                elif isinstance(model_name, str) and model_name.startswith("llama"):
                    # Use internal formatter if available, or manual Llama 2 format
                    if hasattr(self.llm.manager, '_format_llama2_chat'):
                        prompt = self.llm.manager._format_llama2_chat(chat_messages)
                    else:
                        # Manual fallback
                        B_INST, E_INST = "[INST]", "[/INST]"
                        B_SYS, E_SYS = "<<SYS>>\n", "\n<</SYS>>\n\n"
                        prompt = f"{B_INST} {B_SYS}{system_prompt_text}{E_SYS}{messages[-1]['content']} {E_INST}"
                    
                    # FORCE THE ANSWER PREFIX
                    prompt += " Answer:"
                else:
                    # Default format
                    prompt = "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_messages])
                    prompt += "\nAssistant: Answer:"
                
                # Generate with low temperature and stop tokens
                response_text = self.llm.manager.generate(
                    self.llm.model_name, 
                    prompt,
                    temperature=0.1,
                    stop=["User:", "\nUser:", "[INST]"]
                )
                
                # If response starts with space, strip it
                response_text = response_text.lstrip()
                
                return self._clean_response(response_text)

            # OPTION 2: Fallback (same as before)
            prompt = self._format_messages(messages)
            full_prompt = f"System: {system_prompt_text}\n\n{prompt}"
            
            if hasattr(self.llm, 'invoke'):
                response = self.llm.invoke(full_prompt)
            elif hasattr(self.llm, '__call__'):
                response = self.llm(full_prompt)
            else:
                response = str(full_prompt)

            # Extract text from response object
            if hasattr(response, 'content'):
                response_text = response.content or ""
            else:
                response_text = str(response) if response else "I'm sorry, I couldn't generate a response."
            
            return self._clean_response(response_text)
            
        except Exception as e:
            # Re-raise exception so caller can handle it (e.g. fallback)
            raise e
            
    @staticmethod
    def _clean_response(response_text: str) -> str:
        """Clean the response text of reasoning and artifacts"""
        if not response_text:
            return ""
            
        # Clean response: Remove <think>...</think> blocks
        response_text = re.sub(r'<think>.*?</think>', '', response_text, flags=re.DOTALL).strip()
        
        # Check for "**Analysis:**" marker enforced by prompt
        if "**Analysis:**" in response_text:
            parts = response_text.split("**Analysis:**", 1)
            if len(parts) > 1:
                response_text = parts[1].strip()
                return response_text
        
        # Check for "Answer:" prefix enforced by prompt
        if "Answer:" in response_text:
            parts = response_text.split("Answer:", 1)
            if len(parts) > 1:
                response_text = parts[1].strip()
        
        # Aggressive cleaning for Chain-of-Thought patterns
        # Remove "First, I should...", "Okay, so...", etc.
        # We split by double newline and look for the first "clean" paragraph
        
        # Common CoT starting phrases
        cot_patterns = [
            r"^First, I should",
            r"^Okay, so",
            r"^Alright,",
            r"^Let me",
            r"^I need to",
            r"^I remember",
            r"^Hmm,",
            r"^To answer this",
            r"^Thinking Process:",
            r"^Analysis:",
            r"^I think",
            r"^Basically,",
            r"^I'm"
        ]
        
        # If response starts with any CoT pattern, try to find the real answer
        for pattern in cot_patterns:
            if re.search(pattern, response_text, re.IGNORECASE):
                # Look for a double newline which usually separates thought from answer
                parts = response_text.split("\n\n")
                if len(parts) > 1:
                    response_text = parts[-1].strip()
                else:
                    # Try splitting by single newline
                    parts = response_text.split("\n")
                    if len(parts) > 1:
                        # Take the last part that is long enough
                        for part in reversed(parts):
                            if len(part.strip()) > 20:
                                response_text = part.strip()
                                break
                break
                
        return response_text
    
    def _format_messages(self, messages: List[Dict]) -> str:
        """Format messages for LLM prompt"""
        # Add system instruction to force specific behavior
        system_prompt = "You are a helpful crypto assistant. Do not show your internal reasoning. Output your final response starting with 'Answer:'."
        
        formatted = [f"System: {system_prompt}"]
        for msg in messages:
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            formatted.append(f"{role.capitalize()}: {content}")
        
        # Add prompt for assistant to start
        formatted.append("Assistant:")
        
        return "\n".join(formatted)
    
    def simple_chat(self, message: str) -> str:
        """
        Simple chat without context
        
        Args:
            message: User message
        
        Returns:
            Response text
        """
        return self.chat(message, context=None)


# Global chat utility instance
_chat_utility: Optional[ChatUtility] = None


def get_chat_utility() -> ChatUtility:
    """Get or create the global chat utility instance"""
    global _chat_utility
    if _chat_utility is None:
        _chat_utility = ChatUtility()
    return _chat_utility

