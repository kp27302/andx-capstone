"""News Agent - Collects news from Google, analyzes with FinBERT, provides novelty/spam/timeliness scores"""
from crewai import Agent, Task, Crew, Process
from app.config.agent_config import llm
from app.utils.news_scraper import NewsScraper
from app.utils.cache import cache_manager
from app.utils.monitoring import monitor
from app.tokens.news_token import NewsAgentToken
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
import os
import torch
import re

# Try to load FinBERT for sentiment analysis
try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    FINBERT_AVAILABLE = True
except ImportError:
    FINBERT_AVAILABLE = False
    print("WARNING: transformers not available, FinBERT sentiment disabled")


class NewsAgent:
    """News collection and sentiment analysis agent with FinBERT and Google search"""
    
    # FinBERT model path
    FINBERT_PATH = os.getenv("FINBERT_MODEL_PATH", "/home/ubuntu/Xore/backend/llm-models/finbert")
    
    def __init__(self):
        self.agent = Agent(
            role='Crypto News Analyst',
            goal='Collect and analyze news sentiment to inform trading decisions',
            backstory="""You are an expert crypto news analyst who monitors top news sources
            and Google for market-moving events. You analyze sentiment using FinBERT,
            identify trends, assess novelty, spam likelihood, and timeliness of news.
            You understand the difference between FUD and legitimate concerns.""",
            llm=llm,
            verbose=True,
            allow_delegation=True,
            memory=True
        )
        self.scraper = NewsScraper()
        self.cache_prefix = 'news_data'
        
        # Initialize FinBERT
        self.tokenizer = None
        self.model = None
        # Use CPU for FinBERT to avoid OOM when vLLM is running on GPU
        self.device = torch.device("cpu")
        self._load_finbert()
    
    def _load_finbert(self):
        """Load FinBERT model for sentiment analysis"""
        if not FINBERT_AVAILABLE:
            print("FinBERT not available - using keyword-based sentiment")
            return
            
        try:
            if os.path.exists(self.FINBERT_PATH):
                print(f"Loading FinBERT from {self.FINBERT_PATH}...")
                self.tokenizer = AutoTokenizer.from_pretrained(self.FINBERT_PATH)
                self.model = AutoModelForSequenceClassification.from_pretrained(self.FINBERT_PATH)
                self.model.to(self.device)
                self.model.eval()
                print(f"FinBERT loaded successfully on {self.device}")
            else:
                print(f"FinBERT model not found at {self.FINBERT_PATH}")
        except Exception as e:
            print(f"Failed to load FinBERT: {e}")
            self.model = None
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for FinBERT analysis"""
        # Remove URLs
        text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
        # Remove special characters but keep basic punctuation
        text = re.sub(r"[^\w\s.,!?]", " ", text)
        # Normalize whitespace
        text = " ".join(text.split())
        return text[:512]  # FinBERT max length
    
    def _analyze_sentiment_finbert(self, text: str) -> Dict[str, float]:
        """Analyze sentiment using FinBERT model"""
        if self.model is None or self.tokenizer is None:
            return self._analyze_sentiment_keywords(text)
        
        try:
            processed = self._preprocess_text(text)
            inputs = self.tokenizer(
                processed,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512,
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)[0]
            
            # FinBERT outputs: [negative, neutral, positive]
            return {
                "negative": float(probs[0]),
                "neutral": float(probs[1]),
                "positive": float(probs[2]),
                "score": float(probs[2]) - float(probs[0]),  # -1 to +1
            }
        except Exception as e:
            print(f"FinBERT analysis failed: {e}")
            return self._analyze_sentiment_keywords(text)
    
    def _analyze_sentiment_keywords(self, text: str) -> Dict[str, float]:
        """Fallback keyword-based sentiment analysis"""
        text_lower = text.lower()
        
        positive_keywords = [
            'bullish', 'surge', 'soar', 'rally', 'gain', 'profit', 'growth',
            'adoption', 'breakthrough', 'upgrade', 'partnership', 'institutional',
            'approval', 'etf', 'milestone', 'record', 'all-time high', 'ath'
        ]
        
        negative_keywords = [
            'bearish', 'crash', 'plunge', 'drop', 'loss', 'decline', 'fall',
            'hack', 'scam', 'fraud', 'ban', 'regulation', 'crackdown', 'lawsuit',
            'sell-off', 'fear', 'uncertainty', 'risk', 'warning'
        ]
        
        pos_count = sum(1 for word in positive_keywords if word in text_lower)
        neg_count = sum(1 for word in negative_keywords if word in text_lower)
        total = pos_count + neg_count + 1  # +1 to avoid division by zero
        
        pos_prob = pos_count / total
        neg_prob = neg_count / total
        neu_prob = 1 - pos_prob - neg_prob
        
        return {
            "positive": pos_prob,
            "negative": neg_prob,
            "neutral": neu_prob,
            "score": pos_prob - neg_prob,
        }
    
    def _calculate_novelty_score(self, article: Dict, all_articles: List[Dict]) -> float:
        """Calculate novelty score (0-10) - how unique is this article"""
        title = article.get('title', '').lower()
        
        # Check how many other articles have similar titles
        similar_count = 0
        title_words = set(title.split())
        
        for other in all_articles:
            if other.get('url') == article.get('url'):
                continue
            other_title = other.get('title', '').lower()
            other_words = set(other_title.split())
            
            # Calculate word overlap
            overlap = len(title_words & other_words) / max(len(title_words), 1)
            if overlap > 0.5:  # More than 50% overlap
                similar_count += 1
        
        # Novelty decreases with more similar articles
        novelty = max(0, 10 - similar_count * 2)
        return novelty
    
    def _calculate_spam_score(self, article: Dict) -> float:
        """Calculate spam score (0-10) - higher means more likely spam"""
        title = article.get('title', '').lower()
        content = article.get('content', '').lower()
        
        spam_indicators = [
            'click here', 'subscribe', 'limited time', 'act now', 'free',
            'guaranteed', '100%', 'urgent', 'exclusive offer', 'winner',
            'congratulations', 'claim your', 'don\'t miss', 'hurry'
        ]
        
        spam_count = sum(1 for indicator in spam_indicators if indicator in title or indicator in content)
        
        # Check for excessive punctuation
        exclamation_count = title.count('!') + content.count('!')
        if exclamation_count > 3:
            spam_count += 1
        
        # Check for ALL CAPS words
        caps_words = len([w for w in title.split() if w.isupper() and len(w) > 2])
        if caps_words > 2:
            spam_count += 1
        
        return min(10, spam_count * 2)
    
    def _calculate_timeliness_score(self, article: Dict) -> float:
        """Calculate timeliness score (0-10) - how recent is the article"""
        published = article.get('published_at')
        
        if not published:
            return 5  # Unknown, assume medium
        
        if isinstance(published, str):
            try:
                published = datetime.fromisoformat(published.replace('Z', '+00:00'))
            except:
                return 5
        
        now = datetime.now(timezone.utc)
        if published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        
        age_hours = (now - published).total_seconds() / 3600
        
        # Score based on age
        if age_hours < 1:
            return 10  # Very fresh
        elif age_hours < 6:
            return 9
        elif age_hours < 12:
            return 8
        elif age_hours < 24:
            return 7
        elif age_hours < 48:
            return 5
        elif age_hours < 72:
            return 3
        else:
            return 1  # Old news
    
    @monitor.track_performance('news_agent_collect')
    def collect_and_analyze_news(
        self,
        symbol: str = "BTC",
        topic: str = None,
        limit: int = 50,
    ) -> NewsAgentToken:
        """Collect news articles from RSS feeds and Google, analyze with FinBERT"""
        # Check cache
        cache_key_str = f"{symbol}_{topic}" if topic else symbol
        cache_key = cache_manager.cache_key(
            self.cache_prefix,
            cache_key_str,
            datetime.now().strftime('%Y-%m-%d-%H')
        )
        cached = cache_manager.get(cache_key)
        if cached:
            try:
                return NewsAgentToken(**cached)
            except:
                pass
        
        print(f"📰 Collecting news for {symbol} (Topic: {topic})...")
        
        all_articles = []
        
        # 1. Scrape RSS feeds from crypto news sites (General context)
        # Always fetch RSS as a baseline/fallback
        rss_articles = self.scraper.scrape_all_sources(limit_per_source=limit // 8)
        
        # If topic provided, filter RSS articles by topic
        if topic:
            filtered_rss = self.scraper.filter_articles_by_assets(rss_articles, [topic])
            # Check if topic is a symbol or generic term
            if topic in filtered_rss:
                all_articles.extend(filtered_rss[topic])
            else:
                # Generic keyword filter
                topic_lower = topic.lower()
                relevant_rss = [
                    a for a in rss_articles 
                    if topic_lower in a.get('title', '').lower() or topic_lower in a.get('content', '').lower()
                ]
                all_articles.extend(relevant_rss)
        else:
            all_articles.extend(rss_articles)
        
        # 2. Search Google for latest news
        # 2. Search Google for latest news (MANDATORY)
        # We always search Google to ensure fresh, query-relevant results
        if topic:
            # Topic-specific search - Prioritize user query
            google_queries = [
                f"{topic} news",
                f"{topic} latest updates",
                f"{topic} crypto news"
            ]
        else:
            # Symbol-specific search
            asset_name = "Bitcoin" if symbol == "BTC" else "Ethereum" if symbol == "ETH" else symbol
            google_queries = [
                f"{asset_name} news today",
                f"{symbol} price news",
                f"{asset_name} crypto latest",
            ]
        
        print(f"🔍 Executing Google Search for: {google_queries[0]}...")
        for query in google_queries:
            try:
                google_articles = self.scraper.search_google(query, limit=5)
                for article in google_articles:
                    article['source'] = 'google_search'
                all_articles.extend(google_articles)
            except Exception as e:
                print(f"Google search failed for '{query}': {e}")
        
        # Filter by asset only if NO topic is provided (if topic provided, we assume search results are relevant)
        if not topic:
            filtered = self.scraper.filter_articles_by_assets(all_articles, [symbol])
            symbol_articles = filtered.get(symbol, [])
        else:
            # Remove duplicates based on URL
            seen_urls = set()
            symbol_articles = []
            for article in all_articles:
                url = article.get('url')
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    symbol_articles.append(article)
        
        print(f"📰 Found {len(symbol_articles)} articles relevant to request")
        
        # Analyze each article with FinBERT and calculate scores
        analyzed_articles = []
        
        for article in symbol_articles[:limit]:
            # Get text for analysis
            text = f"{article.get('title', '')} {article.get('content', '')}"
            
            # FinBERT sentiment analysis
            sentiment = self._analyze_sentiment_finbert(text)
            
            # Calculate novelty, spam, timeliness scores
            novelty = self._calculate_novelty_score(article, symbol_articles)
            spam = self._calculate_spam_score(article)
            timeliness = self._calculate_timeliness_score(article)
            
            analyzed_article = {
                **article,
                'sentiment': {
                    'score': sentiment['score'],
                    'label': 'positive' if sentiment['score'] > 0.1 else 'negative' if sentiment['score'] < -0.1 else 'neutral',
                    'positive': sentiment['positive'],
                    'negative': sentiment['negative'],
                    'neutral': sentiment['neutral'],
                },
                'scores': {
                    'novelty': round(novelty, 1),
                    'spam': round(spam, 1),
                    'latest': round(timeliness, 1),
                },
            }
            analyzed_articles.append(analyzed_article)
        
        # Sort by timeliness and novelty
        analyzed_articles.sort(key=lambda x: (x['scores']['latest'], x['scores']['novelty']), reverse=True)
        
        # Calculate aggregate sentiment
        if analyzed_articles:
            avg_score = np.mean([a['sentiment']['score'] for a in analyzed_articles])
            sentiment_label = self._score_to_label(avg_score)
        else:
            avg_score = 0.0
            sentiment_label = 'Neutral'
        
        # Create token
        token = NewsAgentToken(
            symbol=symbol,
            articles=analyzed_articles,
            sentiment=sentiment_label,
            sentiment_score=avg_score,
            article_count=len(analyzed_articles)
        )
        
        # Cache result
        cache_manager.set(cache_key, token.to_dict(), ttl=1800)
        
        return token
    
    def _score_to_label(self, score: float) -> str:
        """Convert sentiment score (-1 to +1) to label"""
        if score >= 0.3:
            return 'Extreme Greed'
        elif score >= 0.1:
            return 'Greed'
        elif score >= -0.1:
            return 'Neutral'
        elif score >= -0.3:
            return 'Fear'
        else:
            return 'Extreme Fear'
    
    def get_headlines_summary(self, symbol: str = "BTC", limit: int = 10) -> Dict:
        """Get a summary of top headlines with scores"""
        token = self.collect_and_analyze_news(symbol=symbol, limit=limit)
        
        headlines = []
        for article in token.articles[:limit]:
            headlines.append({
                'title': article.get('title', '')[:100],
                'source': article.get('source', 'unknown'),
                'sentiment': article.get('sentiment', {}),
                'scores': article.get('scores', {}),
                'url': article.get('url', ''),
            })
        
        return {
            'symbol': symbol,
            'overall_sentiment': token.sentiment,
            'overall_score': round(token.sentiment_score, 3),
            'article_count': token.article_count,
            'headlines': headlines,
            'timestamp': datetime.now().isoformat(),
        }
    
    def chat(self, user_message: str, context: str = "", symbol: str = "BTC", user_level: str = "intermediate", user_id: str = "default") -> str:
        """Chat interface that wraps user message as Task"""
        try:
            # Extract topic from user message if it looks like a specific request
            # Simple heuristic: if message contains "news about" or "news for", extract the rest
            topic = None
            lower_msg = user_message.lower()
            if "news about" in lower_msg:
                topic = user_message[lower_msg.find("news about") + 10:].strip()
            elif "news for" in lower_msg:
                topic = user_message[lower_msg.find("news for") + 8:].strip()
            elif "search for" in lower_msg:
                topic = user_message[lower_msg.find("search for") + 10:].strip()
            
            # If topic found, use it. Otherwise default to symbol if it's a general "news" request
            if not topic and ("news" in lower_msg or "latest" in lower_msg):
                topic = symbol
            
            # Collect news data with Google search (Mandatory)
            news_token = self.collect_and_analyze_news(symbol=symbol, topic=topic, limit=20)
            
            # Get top articles for context
            top_articles = news_token.articles[:5] if news_token.articles else []
            articles_summary = "\n".join([
                f"- Article {i+1}: {a.get('title', 'No title')[:100]}...\n  Sentiment: {a.get('sentiment', {}).get('label', 'Unknown')} (Score: {a.get('sentiment', {}).get('score', 0):.2f})\n  Scores: Novelty {a.get('scores', {}).get('novelty', 0)}/10 | Spam {a.get('scores', {}).get('spam', 0)}/10 | Latest {a.get('scores', {}).get('latest', 0)}/10"
                for i, a in enumerate(top_articles)
            ])
            
            task_description = f"""User Request: {user_message}
Topic Analyzed: {topic if topic else symbol}
User Knowledge Level: {user_level.upper()}

News Context:
- Overall Sentiment: {news_token.sentiment} (Score: {news_token.sentiment_score:.2f})
- Articles Found: {news_token.article_count}

Top Articles Breakdown:
{articles_summary}

OUTPUT FORMAT REQUIRED:
1. **One-Line Summary**: [Concise summary of the overall news landscape for this topic]
2. **Sentiment Analysis**: [Overall sentiment label]. [Brief explanation of why, citing mixed/positive/negative signals]
3. **Detailed Breakdown**:
   - Article 1: [One sentence summary]
   - Article 2: [One sentence summary]
   - Article 3: [One sentence summary]

TONE INSTRUCTION:
- If User Level is BEGINNER: Use simple analogies, avoid jargon, explain "why" this matters simply.
- If User Level is ADVANCED: Focus on data, metrics, and specific implications. Be concise.
- Otherwise: Use standard professional crypto terminology.

SOURCES & ANALYSIS (Data for Frontend - DO NOT MODIFY):
{f"- {top_articles[0].get('title')[:30]}... | S:{top_articles[0].get('sentiment', {}).get('score', 0):.2f} N:{top_articles[0].get('scores', {}).get('novelty', 0)} L:{top_articles[0].get('scores', {}).get('latest', 0)} Sp:{top_articles[0].get('scores', {}).get('spam', 0)}" if top_articles else "No articles found"}
{f"- {top_articles[1].get('title')[:30]}... | S:{top_articles[1].get('sentiment', {}).get('score', 0):.2f} N:{top_articles[1].get('scores', {}).get('novelty', 0)} L:{top_articles[1].get('scores', {}).get('latest', 0)} Sp:{top_articles[1].get('scores', {}).get('spam', 0)}" if len(top_articles) > 1 else ""}
{f"- {top_articles[2].get('title')[:30]}... | S:{top_articles[2].get('sentiment', {}).get('score', 0):.2f} N:{top_articles[2].get('scores', {}).get('novelty', 0)} L:{top_articles[2].get('scores', {}).get('latest', 0)} Sp:{top_articles[2].get('scores', {}).get('spam', 0)}" if len(top_articles) > 2 else ""}

Please provide the response strictly in this format. Do not include any introductory text or conversational filler before the One-Line Summary. Start your response immediately with "1. **One-Line Summary**:"."""


            # Execute via ChatUtility to ensure clean output and strict formatting
            from app.utils.chat_utility import get_chat_utility
            chat_util = get_chat_utility()
            
            # Prepend persona to task description
            full_prompt = f"You are an expert News Analyst. {task_description}"
            
            # Get response
            response = ""
            try:
                response = chat_util.chat(full_prompt, context=context, user_level=user_level)
            except Exception as llm_error:
                 print(f"⚠️ LLM Error in NewsAgent: {llm_error}. Using fallback.")
            
            # --- Robustness Check: Ensure Strict Format ---
            required_headers = ["One-Line Summary", "Sentiment Analysis", "Detailed Breakdown"]
            if not response or len(response) < 50 or not any(h in response for h in required_headers):
                
                # Construct Fallback Narrative
                # 1. One-Line Summary
                primary_sentiment = news_token.sentiment
                if not top_articles:
                    summary = f"No major news found for {topic if topic else symbol} at this time."
                else:
                    first_title = top_articles[0].get('title', '')
                    summary = f"News is trending {primary_sentiment.lower()} based on recent headlines, led by reports such as '{first_title[:60]}...'."

                # 2. Sentiment Analysis
                count = news_token.article_count
                score = news_token.sentiment_score
                sentiment_text = f"{primary_sentiment}. Analyzed {count} articles with an aggregate sentiment score of {score:.2f}."
                
                # 3. Detailed Breakdown
                breakdown = ""
                for i, art in enumerate(top_articles[:3]):
                     title = art.get('title', 'Unknown')
                     source = art.get('source', 'Unknown source')
                     breakdown += f"   - Article {i+1}: {title} ({source})\n"
                
                if not breakdown:
                    breakdown = "   - No specific articles to detail.\n"

                formatted_response = (
                    f"1. **One-Line Summary**: {summary}\n"
                    f"2. **Sentiment Analysis**: {sentiment_text}\n"
                    f"3. **Detailed Breakdown**:\n{breakdown}\n"
                )
                
                # Sources & Analysis (Data block)
                sources_block = "SOURCES & ANALYSIS:\n"
                for art in top_articles[:3]:
                     t = art.get('title', '')[:30]
                     s = art.get('sentiment', {}).get('score', 0)
                     n = art.get('scores', {}).get('novelty', 0)
                     l = art.get('scores', {}).get('latest', 0)
                     sp = art.get('scores', {}).get('spam', 0)
                     sources_block += f"- {t}... | S:{float(s):.2f} N:{n} L:{l} Sp:{sp}\n"
                
                response = formatted_response + "\n" + sources_block

            # Add execution steps (Internal logging only)
            steps = [
                f"🔍 Searched Google & RSS for '{topic if topic else symbol}'",
                f"📰 Found {news_token.article_count} articles",
                f"🧠 Analyzed sentiment (Score: {news_token.sentiment_score:.2f})"
            ]
            print("\n".join([f"System Execution: {step}" for step in steps]))
            
            return response
            
        except Exception as e:
            print(f"WARNING: Error in news agent chat: {e}")
            import traceback
            traceback.print_exc()
            return f"1. **One-Line Summary**: Unable to analyze news for {symbol}.\n2. **Sentiment Analysis**: Neutral (Error).\n3. **Detailed Breakdown**: Error details: {str(e)}"
    
    def get_sentiment_summary(self, symbol: str = "BTC") -> Dict:
        """Get quick sentiment summary"""
        try:
            token = self.collect_and_analyze_news(symbol=symbol, limit=20)
            return {
                'symbol': symbol,
                'sentiment': token.sentiment,
                'sentiment_score': token.sentiment_score,
                'article_count': token.article_count,
                'timestamp': datetime.now().isoformat(),
                'method': 'FinBERT' if self.model else 'keyword'
            }
        except Exception as e:
            return {
                'symbol': symbol,
                'sentiment': 'Neutral',
                'sentiment_score': 0.0,
                'article_count': 0,
                'error': str(e)
            }
