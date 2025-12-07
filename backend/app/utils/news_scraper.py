"""Web scraper for top finance and crypto news websites"""
import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import time
import re
from urllib.parse import urljoin, urlparse
import feedparser
import os
from dotenv import load_dotenv

load_dotenv()

class NewsScraper:
    """Scraper for top finance and crypto news websites"""
    
    # Top 50 finance/crypto news sources
    NEWS_SOURCES = {
        'coindesk': {
            'url': 'https://www.coindesk.com',
            'rss': 'https://www.coindesk.com/arc/outboundfeeds/rss/',
            'type': 'rss',
        },
        'cointelegraph': {
            'url': 'https://cointelegraph.com',
            'rss': 'https://cointelegraph.com/rss',
            'type': 'rss',
        },
        'theblock': {
            'url': 'https://www.theblock.co',
            'rss': 'https://www.theblock.co/rss.xml',
            'type': 'rss',
        },
        'decrypt': {
            'url': 'https://decrypt.co',
            'rss': 'https://decrypt.co/feed',
            'type': 'rss',
        },
        'bitcoinmagazine': {
            'url': 'https://bitcoinmagazine.com',
            'rss': 'https://bitcoinmagazine.com/.rss/full/',
            'type': 'rss',
        },
        'cryptonews': {
            'url': 'https://cryptonews.com',
            'rss': 'https://cryptonews.com/news/feed/',
            'type': 'rss',
        },
        'newsbtc': {
            'url': 'https://www.newsbtc.com',
            'rss': 'https://www.newsbtc.com/feed/',
            'type': 'rss',
        },
        'cryptoslate': {
            'url': 'https://cryptoslate.com',
            'rss': 'https://cryptoslate.com/feed/',
            'type': 'rss',
        },
    }
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def fetch_rss_feed(self, rss_url: str, limit: int = 50) -> List[Dict]:
        """Fetch articles from RSS feed"""
        articles = []
        try:
            feed = feedparser.parse(rss_url)
            for entry in feed.entries[:limit]:
                articles.append({
                    'title': entry.get('title', ''),
                    'content': entry.get('summary', '') or entry.get('description', ''),
                    'url': entry.get('link', ''),
                    'published_at': self._parse_date(entry.get('published', '')),
                    'source': feed.feed.get('title', 'Unknown')
                })
        except Exception as e:
            print(f"WARNING: Error fetching RSS feed {rss_url}: {e}")
        
        return articles
    
    def _parse_date(self, date_str: str) -> datetime:
        """Parse various date formats"""
        if not date_str:
            return datetime.now()
        
        date_formats = [
            '%a, %d %b %Y %H:%M:%S %z',
            '%a, %d %b %Y %H:%M:%S %Z',
            '%Y-%m-%d %H:%M:%S',
            '%Y-%m-%dT%H:%M:%S',
            '%Y-%m-%dT%H:%M:%SZ',
            '%d %b %Y',
            '%B %d, %Y'
        ]
        
        for fmt in date_formats:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except:
                continue
        
        return datetime.now()
    
    def scrape_source(self, source_name: str, source_config: Dict, limit: int = 50) -> List[Dict]:
        """Scrape articles from a single source"""
        articles = []
        
        try:
            if source_config.get('type') == 'rss' and source_config.get('rss'):
                articles = self.fetch_rss_feed(source_config['rss'], limit)
                for article in articles:
                    article['source'] = source_name
        except Exception as e:
            print(f"WARNING: Error scraping {source_name}: {e}")
        
        return articles
    
    def scrape_all_sources(self, limit_per_source: int = 10) -> List[Dict]:
        """Scrape articles from all configured sources"""
        all_articles = []
        
        print(f" Scraping {len(self.NEWS_SOURCES)} news sources...")
        
        for source_name, source_config in list(self.NEWS_SOURCES.items())[:50]:
            try:
                articles = self.scrape_source(source_name, source_config, limit_per_source)
                all_articles.extend(articles)
                print(f" {source_name}: {len(articles)} articles")
            except Exception as e:
                print(f"ERROR: {source_name}: Error - {e}")
            
            time.sleep(1)  # Rate limiting
        
        print(f" Total articles collected: {len(all_articles)}")
        return all_articles
    
    def filter_articles_by_assets(self, articles: List[Dict], assets: List[str] = ['BTC', 'ETH']) -> Dict[str, List[Dict]]:
        """Filter articles by mentioned assets - enhanced to catch more mentions"""
        filtered = {asset: [] for asset in assets}
        
        asset_keywords = {
            'BTC': [
                'bitcoin', 'btc', '₿', 'bitcoin network', 'bitcoin price', 
                'bitcoin price', 'btc price', 'bitcoin market', 'btc market',
                'bitcoin etf', 'btc etf', 'bitcoin halving', 'btc halving',
                'bitcoin adoption', 'btc adoption', 'bitcoin regulation', 'btc regulation'
            ],
            'ETH': [
                'ethereum', 'eth', 'Ξ', 'ethereum network', 'ethereum price',
                'eth price', 'ethereum market', 'eth market', 'eth2', 'eth 2.0',
                'ethereum 2.0', 'ethereum upgrade', 'eth upgrade', 'ethereum merge',
                'eth merge', 'ethereum staking', 'eth staking', 'ethereum defi', 'eth defi'
            ]
        }
        
        for article in articles:
            # Check both title and content for mentions
            title = article.get('title', '').lower()
            content = article.get('content', '').lower()
            text = f"{title} {content}"
            
            for asset in assets:
                keywords = asset_keywords.get(asset, [asset.lower()])
                # Check if any keyword appears in title (stronger match) or content
                title_match = any(keyword in title for keyword in keywords)
                content_match = any(keyword in content for keyword in keywords)
                
                if title_match or content_match:
                    # Add mention context to article
                    article_with_context = article.copy()
                    article_with_context['asset_mentioned'] = asset
                    article_with_context['mention_in_title'] = title_match
                    filtered[asset].append(article_with_context)
        
        return filtered

    def search_google(self, query: str, limit: int = 3) -> List[Dict]:
        """Search Google for latest news and scrape content"""
        print(f"🔍 Searching Google for: {query}")
        articles = []
        try:
            from googlesearch import search
            
            # Search for news specifically
            search_query = f"{query} news"
            urls = list(search(search_query, num_results=limit, advanced=True))
            
            for result in urls[:limit]:
                try:
                    print(f"  Scraping: {result.url}")
                    article_data = self._scrape_article_url(result.url)
                    if article_data:
                        # Add metadata from search result if available
                        if not article_data.get('title') and result.title:
                            article_data['title'] = result.title
                        if not article_data.get('content') and result.description:
                            article_data['content'] = result.description
                            
                        articles.append(article_data)
                except Exception as e:
                    print(f"  Failed to scrape {result.url}: {e}")
                    
        except ImportError:
            print("ERROR: googlesearch-python not installed")
        except Exception as e:
            print(f"ERROR: Google search failed: {e}")
            
        return articles

    def _scrape_article_url(self, url: str) -> Optional[Dict]:
        """Scrape a single article URL (moved from NewsAgent to share logic)"""
        try:
            # Skip PDF/Binary files
            if url.endswith(('.pdf', '.jpg', '.png')):
                return None
                
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = self.session.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Try to extract title
            title = soup.find('title')
            title_text = title.get_text().strip() if title else ''
            
            # Try to extract main content
            content_selectors = [
                'article', '.article-content', '.post-content', 
                '.entry-content', 'main', '[role="article"]',
                '.story-content', '.rich-text'
            ]
            
            content_text = ''
            for selector in content_selectors:
                content_elem = soup.select_one(selector)
                if content_elem:
                    # Remove script/style
                    for script in content_elem(["script", "style", "nav", "footer", "header"]):
                        script.decompose()
                    content_text = content_elem.get_text(separator=' ', strip=True)
                    if len(content_text) > 200:
                        break
            
            # Fallback to paragraphs
            if not content_text or len(content_text) < 200:
                paragraphs = soup.find_all('p')
                content_text = ' '.join([p.get_text() for p in paragraphs[:20]])
            
            return {
                'title': title_text,
                'content': content_text[:5000],
                'url': url,
                'published_at': datetime.now() # Approximate
            }
        except Exception as e:
            # print(f"WARNING: Error scraping URL {url}: {e}")
            return None
