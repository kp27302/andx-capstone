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
            print(f"⚠️ Error fetching RSS feed {rss_url}: {e}")
        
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
            print(f"⚠️ Error scraping {source_name}: {e}")
        
        return articles
    
    def scrape_all_sources(self, limit_per_source: int = 10) -> List[Dict]:
        """Scrape articles from all configured sources"""
        all_articles = []
        
        print(f"📰 Scraping {len(self.NEWS_SOURCES)} news sources...")
        
        for source_name, source_config in list(self.NEWS_SOURCES.items())[:50]:
            try:
                articles = self.scrape_source(source_name, source_config, limit_per_source)
                all_articles.extend(articles)
                print(f"✅ {source_name}: {len(articles)} articles")
            except Exception as e:
                print(f"❌ {source_name}: Error - {e}")
            
            time.sleep(1)  # Rate limiting
        
        print(f"✅ Total articles collected: {len(all_articles)}")
        return all_articles
    
    def filter_articles_by_assets(self, articles: List[Dict], assets: List[str] = ['BTC', 'ETH']) -> Dict[str, List[Dict]]:
        """Filter articles by mentioned assets"""
        filtered = {asset: [] for asset in assets}
        
        asset_keywords = {
            'BTC': ['bitcoin', 'btc', '₿', 'bitcoin network', 'bitcoin price'],
            'ETH': ['ethereum', 'eth', 'Ξ', 'ethereum network', 'ethereum price', 'eth2', 'eth 2.0']
        }
        
        for article in articles:
            text = f"{article.get('title', '')} {article.get('content', '')}".lower()
            
            for asset in assets:
                keywords = asset_keywords.get(asset, [asset.lower()])
                if any(keyword in text for keyword in keywords):
                    filtered[asset].append(article)
        
        return filtered

