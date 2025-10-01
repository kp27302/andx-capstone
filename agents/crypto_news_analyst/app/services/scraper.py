"""
Web scraping services for crypto news and social media
"""
import asyncio
import aiohttp
import feedparser
from bs4 import BeautifulSoup
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import re
from loguru import logger
from urllib.parse import urljoin, urlparse

class NewsScraper:
    def __init__(self):
        self.session = None
        self.crypto_keywords = [
            'bitcoin', 'btc', 'ethereum', 'eth', 'crypto', 'cryptocurrency',
            'blockchain', 'defi', 'nft', 'altcoin', 'trading', 'hodl',
            'binance', 'coinbase', 'crypto market', 'digital currency'
        ]
        
        # Major crypto news sources
        self.news_sources = {
            'coindesk': {
                'rss': 'https://www.coindesk.com/arc/outboundfeeds/rss/?outputType=xml',
                'base_url': 'https://www.coindesk.com'
            },
            'cointelegraph': {
                'rss': 'https://cointelegraph.com/rss',
                'base_url': 'https://cointelegraph.com'
            },
            'decrypt': {
                'rss': 'https://decrypt.co/feed',
                'base_url': 'https://decrypt.co'
            },
            'theblock': {
                'rss': 'https://www.theblock.co/rss.xml',
                'base_url': 'https://www.theblock.co'
            }
        }
    
    async def __aenter__(self):
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30),
            headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def scrape_news_sources(self) -> List[Dict]:
        """Scrape all configured news sources"""
        all_articles = []
        
        for source_name, source_config in self.news_sources.items():
            try:
                articles = await self._scrape_rss_feed(source_name, source_config)
                all_articles.extend(articles)
                logger.info(f"Scraped {len(articles)} articles from {source_name}")
            except Exception as e:
                logger.error(f"Failed to scrape {source_name}: {e}")
        
        return all_articles
    
    async def _scrape_rss_feed(self, source_name: str, source_config: Dict) -> List[Dict]:
        """Scrape individual RSS feed"""
        articles = []
        
        try:
            async with self.session.get(source_config['rss']) as response:
                if response.status == 200:
                    content = await response.text()
                    feed = feedparser.parse(content)
                    
                    for entry in feed.entries[:20]:  # Limit to 20 most recent
                        article = await self._process_article(entry, source_name, source_config)
                        if article and self._is_crypto_related(article['title'] + ' ' + article.get('content', '')):
                            articles.append(article)
        
        except Exception as e:
            logger.error(f"Error scraping RSS feed for {source_name}: {e}")
        
        return articles
    
    async def _process_article(self, entry, source_name: str, source_config: Dict) -> Optional[Dict]:
        """Process individual article entry"""
        try:
            # Extract basic information
            title = entry.get('title', '')
            link = entry.get('link', '')
            published = entry.get('published_parsed')
            
            if published:
                published_at = datetime(*published[:6])
            else:
                published_at = datetime.utcnow()
            
            # Get full article content
            content = await self._get_article_content(link)
            
            return {
                'title': title,
                'content': content,
                'url': link,
                'source': source_name,
                'published_at': published_at,
                'scraped_at': datetime.utcnow(),
                'raw_data': {
                    'summary': entry.get('summary', ''),
                    'tags': [tag.term for tag in entry.get('tags', [])],
                    'author': entry.get('author', '')
                }
            }
        
        except Exception as e:
            logger.error(f"Error processing article: {e}")
            return None
    
    async def _get_article_content(self, url: str) -> str:
        """Extract full article content from URL"""
        try:
            async with self.session.get(url) as response:
                if response.status == 200:
                    html = await response.text()
                    soup = BeautifulSoup(html, 'html.parser')
                    
                    # Remove script and style elements
                    for script in soup(["script", "style"]):
                        script.decompose()
                    
                    # Try to find main content
                    content_selectors = [
                        'article',
                        '.article-content',
                        '.post-content',
                        '.entry-content',
                        'main',
                        '.content'
                    ]
                    
                    content = ""
                    for selector in content_selectors:
                        element = soup.select_one(selector)
                        if element:
                            content = element.get_text(strip=True)
                            break
                    
                    if not content:
                        content = soup.get_text(strip=True)
                    
                    return content[:2000]  # Limit content length
        
        except Exception as e:
            logger.error(f"Error getting article content from {url}: {e}")
            return ""
    
    def _is_crypto_related(self, text: str) -> bool:
        """Check if text is crypto-related"""
        text_lower = text.lower()
        return any(keyword in text_lower for keyword in self.crypto_keywords)

class SocialMediaScraper:
    def __init__(self, twitter_bearer_token: str = None):
        self.twitter_bearer_token = twitter_bearer_token
        self.crypto_hashtags = [
            '#bitcoin', '#btc', '#ethereum', '#eth', '#crypto', '#cryptocurrency',
            '#blockchain', '#defi', '#nft', '#altcoin', '#trading', '#hodl'
        ]
        self.crypto_keywords = [
            'bitcoin', 'btc', 'ethereum', 'eth', 'crypto', 'cryptocurrency',
            'blockchain', 'defi', 'nft', 'altcoin', 'trading', 'hodl',
            'binance', 'coinbase', 'solana', 'cardano', 'polkadot'
        ]
    
    async def scrape_twitter_posts(self, max_results: int = 100) -> List[Dict]:
        """Scrape Twitter posts using Twitter API v2"""
        if not self.twitter_bearer_token:
            logger.warning("Twitter bearer token not provided")
            return []
        
        try:
            import tweepy
            
            # Initialize Twitter API client
            client = tweepy.Client(bearer_token=self.twitter_bearer_token)
            
            # Search for crypto-related tweets
            tweets = []
            
            # Search queries for different crypto topics
            search_queries = [
                "bitcoin OR btc OR ethereum OR eth OR crypto OR cryptocurrency",
                "blockchain OR defi OR nft OR altcoin",
                "binance OR coinbase OR solana OR cardano"
            ]
            
            for query in search_queries:
                try:
                    response = client.search_recent_tweets(
                        query=query,
                        max_results=min(50, max_results // len(search_queries)),
                        tweet_fields=['created_at', 'author_id', 'public_metrics'],
                        user_fields=['username', 'verified']
                    )
                    
                    if response.data:
                        for tweet in response.data:
                            # Get user info
                            user_info = None
                            if hasattr(response, 'includes') and response.includes and 'users' in response.includes:
                                for user in response.includes['users']:
                                    if user.id == tweet.author_id:
                                        user_info = user
                                        break
                            
                            tweet_data = {
                                'post_id': tweet.id,
                                'content': tweet.text,
                                'author': user_info.username if user_info else f"user_{tweet.author_id}",
                                'platform': 'twitter',
                                'posted_at': tweet.created_at,
                                'scraped_at': datetime.utcnow(),
                                'raw_data': {
                                    'author_id': tweet.author_id,
                                    'public_metrics': tweet.public_metrics,
                                    'verified': user_info.verified if user_info else False
                                }
                            }
                            
                            # Check if tweet is crypto-related
                            if self._is_crypto_related(tweet.text):
                                tweets.append(tweet_data)
                
                except Exception as e:
                    logger.error(f"Error searching tweets with query '{query}': {e}")
                    continue
            
            logger.info(f"Scraped {len(tweets)} tweets from Twitter")
            
            # Log first few tweets for debugging
            for i, tweet in enumerate(tweets[:3]):
                logger.info(f"Tweet {i+1}: {tweet.get('text', 'No text')[:100]}...")
            
            return tweets[:max_results]
            
        except ImportError:
            logger.error("tweepy not installed. Install with: pip install tweepy")
            return []
        except Exception as e:
            logger.error(f"Twitter scraping failed: {e}")
            return []
    
    def _is_crypto_related(self, text: str) -> bool:
        """Check if text is crypto-related"""
        text_lower = text.lower()
        return any(keyword in text_lower for keyword in self.crypto_keywords)
    
    async def scrape_reddit_posts(self, subreddits: List[str] = None) -> List[Dict]:
        """Scrape Reddit posts from crypto subreddits"""
        if not subreddits:
            subreddits = ['cryptocurrency', 'bitcoin', 'ethereum', 'cryptomarkets']
        
        posts = []
        # Reddit scraping would require PRAW implementation
        logger.info("Reddit scraping requires PRAW implementation")
        return posts

# Global scraper instances
news_scraper = NewsScraper()
social_scraper = SocialMediaScraper()  # Token will be set by api.py startup_event
