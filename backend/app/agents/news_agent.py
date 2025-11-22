"""News Agent - Collects and analyzes news sentiment"""
from crewai import Agent
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from typing import Dict, List
from datetime import datetime
from app.config.agent_config import llm
from app.utils.news_scraper import NewsScraper
from app.utils.cache import cache_manager
from app.utils.monitoring import monitor
from app.tokens.news_token import NewsAgentToken
import numpy as np

class NewsAgent:
    """News collection and sentiment analysis agent using FinBERT"""
    
    def __init__(self):
        self.agent = Agent(
            role='News Sentiment Analyst',
            goal='Collect finance news and analyze sentiment for cryptocurrency assets',
            backstory="""You are an expert news analyst specializing in cryptocurrency markets.
            You scrape news from top finance sources, filter articles relevant to specific assets,
            and analyze sentiment using FinBERT model to provide sentiment scores.""",
            llm=llm,
            verbose=True,
            allow_delegation=True
        )
        self.scraper = NewsScraper()
        self._load_finbert()
        self.cache_prefix = 'sentiment_data'
    
    def _load_finbert(self):
        """Load FinBERT model for sentiment analysis"""
        try:
            model_name = "ProsusAI/finbert"
            print(f"📥 Loading FinBERT model: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.eval()
            print("✅ FinBERT model loaded")
        except Exception as e:
            print(f"⚠️ Error loading FinBERT: {e}")
            self.tokenizer = None
            self.model = None
    
    @monitor.track_performance('news_agent_collect')
    def collect_and_analyze_news(
        self,
        symbol: str,
        limit: int = 50
    ) -> NewsAgentToken:
        """Collect news and analyze sentiment"""
        # Check cache
        cache_key = cache_manager.cache_key(
            self.cache_prefix,
            symbol,
            limit
        )
        cached = cache_manager.get(cache_key)
        # Skip cache reconstruction - to_dict() doesn't preserve all data needed
        # if cached:
        #     return NewsAgentToken(**cached)
        
        print(f"📰 Collecting news for {symbol}...")
        
        # Scrape news from all sources
        all_articles = self.scraper.scrape_all_sources(limit_per_source=10)
        
        # Filter articles by asset
        filtered = self.scraper.filter_articles_by_assets(all_articles, [symbol])
        articles = filtered.get(symbol, [])
        
        print(f"✅ Found {len(articles)} articles for {symbol}")
        
        # Analyze sentiment
        sentiment_scores = {}
        for article in articles:
            text = f"{article.get('title', '')} {article.get('content', '')}"
            score = self._analyze_sentiment(text)
            sentiment_scores[article.get('url', 'unknown')] = score
        
        # Aggregate sentiment
        aggregated = self._aggregate_sentiment(sentiment_scores)
        
        # Create token
        token = NewsAgentToken(
            symbol=symbol,
            articles=articles,
            sentiment_scores=sentiment_scores,
            aggregated_sentiment=aggregated
        )
        
        # Cache result
        cache_manager.set(cache_key, token.to_dict(), ttl=180)
        
        return token
    
    def _analyze_sentiment(self, text: str) -> float:
        """Analyze sentiment using FinBERT"""
        if not self.model or not self.tokenizer:
            # Fallback: simple keyword-based sentiment
            positive_words = ['bullish', 'surge', 'rally', 'gain', 'up', 'positive']
            negative_words = ['bearish', 'crash', 'drop', 'loss', 'down', 'negative']
            text_lower = text.lower()
            pos_count = sum(1 for word in positive_words if word in text_lower)
            neg_count = sum(1 for word in negative_words if word in text_lower)
            if pos_count > neg_count:
                return 0.5
            elif neg_count > pos_count:
                return -0.5
            return 0.0
        
        try:
            # Tokenize and predict
            inputs = self.tokenizer(
                text[:512],  # Limit length
                return_tensors="pt",
                truncation=True,
                max_length=512
            )
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            # FinBERT labels: positive, negative, neutral
            # Map to -1 to 1 scale
            positive_score = predictions[0][0].item()
            negative_score = predictions[0][1].item()
            neutral_score = predictions[0][2].item()
            
            # Convert to -1 to 1 scale
            sentiment = positive_score - negative_score
            return sentiment
        
        except Exception as e:
            print(f"⚠️ Error in sentiment analysis: {e}")
            return 0.0
    
    def _aggregate_sentiment(self, sentiment_scores: Dict[str, float]) -> Dict[str, float]:
        """Aggregate sentiment scores"""
        if not sentiment_scores:
            return {'mean': 0.0, 'median': 0.0, 'std': 0.0}
        
        scores = list(sentiment_scores.values())
        return {
            'mean': float(np.mean(scores)),
            'median': float(np.median(scores)),
            'std': float(np.std(scores)),
            'min': float(np.min(scores)),
            'max': float(np.max(scores))
        }

