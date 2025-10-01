#!/usr/bin/env python3
"""
Simple test script for crypto sentiment analysis without database dependencies
"""
import asyncio
import sys
from pathlib import Path

# Add the app directory to Python path
sys.path.append(str(Path(__file__).parent / "app"))

from app.services.scraper import NewsScraper
from app.services.classifier import QualityClassifier

async def test_scraper():
    """Test the news scraper"""
    print("Testing News Scraper...")
    
    async with NewsScraper() as scraper:
        articles = await scraper.scrape_news_sources()
        
        print(f"Scraped {len(articles)} articles")
        
        for i, article in enumerate(articles[:3]):  # Show first 3
            print(f"\nArticle {i+1}:")
            print(f"Title: {article['title']}")
            print(f"Source: {article['source']}")
            print(f"URL: {article['url']}")
            print(f"Content preview: {article.get('content', '')[:200]}...")

def test_classifier():
    """Test the quality classifier"""
    print("\nTesting Quality Classifier...")
    
    classifier = QualityClassifier()
    
    # Test articles
    test_articles = [
        {
            "title": "Bitcoin Reaches New All-Time High",
            "content": "Bitcoin has reached a new all-time high of $100,000, driven by institutional adoption and positive market sentiment.",
            "url": "https://coindesk.com/bitcoin-ath",
            "source": "coindesk",
            "published_at": "2024-01-15T10:00:00Z"
        },
        {
            "title": "FREE BITCOIN GIVEAWAY!!!",
            "content": "Click here to get free bitcoin! Guaranteed profit! No risk!",
            "url": "https://scam-site.com/free-bitcoin",
            "source": "unknown",
            "published_at": "2024-01-15T10:00:00Z"
        }
    ]
    
    for i, article in enumerate(test_articles):
        result = classifier.classify_article(article)
        print(f"\nArticle {i+1}: {article['title']}")
        print(f"Reliability: {result['reliability_score']:.3f}")
        print(f"Novelty: {result['novelty_score']:.3f}")
        print(f"Spam Score: {result['spam_score']:.3f}")
        print(f"Is Spam: {result['is_spam']}")
        print(f"Coin Type: {result['coin_type']}")

async def main():
    """Run tests"""
    print("Crypto Sentiment Analysis Agent - Simple Test")
    print("=" * 50)
    
    # Test classifier (no external dependencies)
    test_classifier()
    
    # Test scraper (requires internet)
    try:
        await test_scraper()
    except Exception as e:
        print(f"Scraper test failed: {e}")
        print("This is expected if there are network issues or if the news sources are not accessible.")
    
    print("\nSimple test completed!")

if __name__ == "__main__":
    asyncio.run(main())
