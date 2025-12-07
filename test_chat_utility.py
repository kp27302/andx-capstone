import sys
import os
import re

# Mock the ChatUtility class to test _clean_response
class ChatUtility:
    @staticmethod
    def _clean_response(response_text: str) -> str:
        """Clean the response text of reasoning and artifacts"""
        if not response_text:
            return ""
            
        # Clean response: Remove <think>...</think> blocks
        response_text = re.sub(r'<think>.*?</think>', '', response_text, flags=re.DOTALL).strip()
        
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
            r"^Basically,"
        ]
        
        # If response starts with any CoT pattern, try to find the real answer
        for pattern in cot_patterns:
            if re.search(pattern, response_text, re.IGNORECASE):
                # Look for a double newline which usually separates thought from answer
                parts = response_text.split("\n\n")
                if len(parts) > 1:
                    # Assume the last part is the answer if the first part looks like thought
                    # But sometimes thoughts are multiple paragraphs.
                    # Let's try to find the part that DOESN'T start with these patterns
                    # Or just take the last substantial part
                    response_text = parts[-1].strip()
                break
                
        return response_text

def test_cleaning():
    examples = [
        "Answer: This is the answer.",
        "<think>Thinking...</think> This is the answer.",
        "First, I should consider X.\n\nThis is the answer.",
        "I think the key is X.\n\nHowever, the market is bullish.",
        "I'm analyzing the market.\n\nIt looks bullish.",
        "Okay, so the RSI is 50.\n\nTherefore, hold.",
        "I think the key here is to consider the confidence level of the backtest signal. Since it's high, maybe the algorithm has a good track record, so I should trust it more than the individual indicators. Also, the current price"
    ]
    
    print("Testing ChatUtility._clean_response:")
    for i, ex in enumerate(examples):
        cleaned = ChatUtility._clean_response(ex)
        print(f"\nExample {i+1}:")
        print(f"Input: {ex!r}")
        print(f"Output: {cleaned!r}")

if __name__ == "__main__":
    test_cleaning()
