#!/usr/bin/env python3
"""
Test script for Crypto Sentiment Analysis Agent
"""
import asyncio
import sys
from pathlib import Path

# Add the app directory to Python path
sys.path.append(str(Path(__file__).parent / "app"))

from app.services.sentiment_analyzer import FinBERTAnalyzer, DeepSeekAnalyzer
from app.services.classifier import QualityClassifier
from app.config import settings

async def test_sentiment_analysis():
    """Test sentiment analysis functionality"""
    print("Testing Sentiment Analysis...")
    
    # Test texts
    test_texts = [
        "Bitcoin is going to the moon! 🚀",
        "The crypto market is crashing badly",
        "Ethereum network upgrade was successful",
        "This is a scam, don't invest!",
        "Cryptocurrency adoption is increasing globally"
    ]
    
    try:
        # Test FinBERT
        print("\n--- Testing FinBERT ---")
        finbert = FinBERTAnalyzer(settings.FINBERT_MODEL_PATH)
        
        for text in test_texts:
            result = await finbert.analyze_sentiment(text)
            print(f"Text: {text}")
            print(f"Sentiment: {result['sentiment']}, Confidence: {result['confidence']:.3f}")
            print()
    
    except Exception as e:
        print(f"FinBERT test failed: {e}")
    
    try:
        # Test DeepSeek
        print("\n--- Testing DeepSeek ---")
        deepseek = DeepSeekAnalyzer(settings.DEEPSEEK_MODEL_PATH)
        
        for text in test_texts[:2]:  # Test fewer to avoid long processing
            result = await deepseek.analyze_sentiment(text)
            print(f"Text: {text}")
            print(f"Sentiment: {result['sentiment']}, Confidence: {result['confidence']:.3f}")
            print()
    
    except Exception as e:
        print(f"DeepSeek test failed: {e}")

def test_classifier():
    """Test quality classifier"""
    print("\n--- Testing Quality Classifier ---")
    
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
    
    for article in test_articles:
        result = classifier.classify_article(article)
        print(f"Title: {article['title']}")
        print(f"Reliability: {result['reliability_score']:.3f}")
        print(f"Novelty: {result['novelty_score']:.3f}")
        print(f"Spam Score: {result['spam_score']:.3f}")
        print(f"Is Spam: {result['is_spam']}")
        print(f"Coin Type: {result['coin_type']}")
        print()

async def main():
    """Run all tests"""
    print("Crypto Sentiment Analysis Agent - Test Suite")
    print("=" * 50)
    
    # Test classifier (doesn't require models)
    test_classifier()
    
    # Test sentiment analysis (requires models)
    await test_sentiment_analysis()
    
    print("\nTest completed!")

if __name__ == "__main__":
    asyncio.run(main())
