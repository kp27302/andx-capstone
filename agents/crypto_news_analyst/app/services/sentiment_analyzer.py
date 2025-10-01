"""
Sentiment analysis services using FinBERT and DeepSeek
"""
import asyncio
import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, List, Optional, Tuple
import re
import numpy as np
from loguru import logger
from datetime import datetime
import json

class FinBERTAnalyzer:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        # Force CPU to avoid CUDA memory issues
        self.device = torch.device('cpu')
        self._load_model()
    
    def _load_model(self):
        """Load FinBERT model and tokenizer"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"FinBERT model loaded from {self.model_path}")
        except Exception as e:
            logger.error(f"Failed to load FinBERT model: {e}")
            raise
    
    async def analyze_sentiment(self, text: str) -> Dict:
        """Analyze sentiment using FinBERT"""
        try:
            # Preprocess text
            processed_text = self._preprocess_text(text)
            
            # Tokenize
            inputs = self.tokenizer(
                processed_text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            ).to(self.device)
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=-1)
                predicted_class = torch.argmax(probabilities, dim=-1).item()
                confidence = probabilities[0][predicted_class].item()
            
            # Map to sentiment labels
            sentiment_labels = ['negative', 'neutral', 'positive']
            sentiment = sentiment_labels[predicted_class]
            
            return {
                'sentiment': sentiment,
                'confidence': float(confidence),
                'model': 'finbert',
                'probabilities': {
                    'negative': float(probabilities[0][0]),
                    'neutral': float(probabilities[0][1]),
                    'positive': float(probabilities[0][2])
                }
            }
        
        except Exception as e:
            logger.error(f"FinBERT analysis failed: {e}")
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'model': 'finbert',
                'error': str(e)
            }
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for analysis"""
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?]', ' ', text)
        # Normalize whitespace
        text = ' '.join(text.split())
        return text[:2000]  # Limit length

class DeepSeekAnalyzer:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_available = False
        self._load_model()
    
    def _load_model(self):
        """Load DeepSeek model and tokenizer"""
        try:
            # Check if model path exists
            if not os.path.exists(self.model_path):
                logger.warning(f"DeepSeek model path does not exist: {self.model_path}")
                self.is_available = False
                return
            
            # DeepSeek model loading is currently disabled due to model format issues
            # The path points to a directory but we need specific model files
            logger.warning(f"DeepSeek model integration disabled - path format issue: {self.model_path}")
            self.model = None
            self.tokenizer = None
            self.is_available = False
        except Exception as e:
            logger.error(f"Failed to load DeepSeek model: {e}")
            self.is_available = False
    
    async def analyze_sentiment(self, text: str) -> Dict:
        """Analyze sentiment using DeepSeek"""
        if not self.is_available:
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'model': 'deepseek',
                'error': 'DeepSeek model not available'
            }
        
        try:
            # Create prompt for sentiment analysis
            prompt = f"""Analyze the sentiment of the following cryptocurrency-related text and respond with a JSON object containing sentiment, confidence, and reasoning.

Text: "{text[:1000]}"

Respond with JSON format:
{{
    "sentiment": "positive/negative/neutral",
    "confidence": 0.0-1.0,
    "reasoning": "brief explanation"
}}"""
            
            # Tokenize and generate
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=200,
                    temperature=0.3,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                return {
                    'sentiment': result.get('sentiment', 'neutral'),
                    'confidence': float(result.get('confidence', 0.5)),
                    'model': 'deepseek',
                    'reasoning': result.get('reasoning', ''),
                    'raw_response': response
                }
            else:
                # Fallback parsing
                return self._fallback_parse(response)
        
        except Exception as e:
            logger.error(f"DeepSeek analysis failed: {e}")
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'model': 'deepseek',
                'error': str(e)
            }
    
    def _fallback_parse(self, response: str) -> Dict:
        """Fallback parsing when JSON extraction fails"""
        response_lower = response.lower()
        
        if 'positive' in response_lower:
            sentiment = 'positive'
        elif 'negative' in response_lower:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        # Extract confidence from response
        confidence_match = re.search(r'confidence[:\s]*([0-9.]+)', response_lower)
        confidence = float(confidence_match.group(1)) if confidence_match else 0.5
        
        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'model': 'deepseek',
            'reasoning': 'Fallback parsing used',
            'raw_response': response
        }

class SentimentAnalyzer:
    def __init__(self, finbert_path: str, deepseek_path: str):
        self.finbert = FinBERTAnalyzer(finbert_path)
        self.deepseek = DeepSeekAnalyzer(deepseek_path)
        self.confidence_threshold = 0.5
    
    async def analyze(self, text: str, force_model: str = None) -> Dict:
        """Analyze sentiment with fallback logic"""
        if force_model == 'deepseek' and self.deepseek.is_available:
            return await self.deepseek.analyze_sentiment(text)
        
        # Try FinBERT first
        finbert_result = await self.finbert.analyze_sentiment(text)
        
        # If confidence is low and DeepSeek is available, try DeepSeek
        if finbert_result['confidence'] < self.confidence_threshold and self.deepseek.is_available:
            logger.info("Low FinBERT confidence, trying DeepSeek")
            deepseek_result = await self.deepseek.analyze_sentiment(text)
            
            # Use DeepSeek if it has higher confidence
            if deepseek_result['confidence'] > finbert_result['confidence']:
                return deepseek_result
            else:
                # Mark as FinBERT with low confidence
                finbert_result['fallback_used'] = True
                return finbert_result
        
        return finbert_result
    
    async def batch_analyze(self, texts: List[str]) -> List[Dict]:
        """Analyze multiple texts in batch"""
        results = []
        for text in texts:
            result = await self.analyze(text)
            results.append(result)
        return results

# Global analyzer instance
sentiment_analyzer = None

def initialize_analyzer(finbert_path: str, deepseek_path: str):
    """Initialize global sentiment analyzer"""
    global sentiment_analyzer
    sentiment_analyzer = SentimentAnalyzer(finbert_path, deepseek_path)
    return sentiment_analyzer
