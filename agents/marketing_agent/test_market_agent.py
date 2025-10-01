#!/usr/bin/env python3
"""
Test script for the enhanced Market Analysis Agent with multi-model support
"""

import asyncio
import json
from market_agent import MarketAnalysisEngine

async def test_market_agent():
    """Test the market analysis agent with multiple models"""
    print("🚀 Testing Enhanced Market Analysis Agent")
    print("=" * 50)
    
    # Initialize the market engine
    print("Initializing Market Analysis Engine...")
    market_engine = MarketAnalysisEngine()
    
    # Test coins
    test_coins = ["BTC", "ETH", "SOL"]
    
    print(f"\n📊 Testing analysis for: {', '.join(test_coins)}")
    print("-" * 50)
    
    for coin in test_coins:
        print(f"\n🔍 Analyzing {coin}...")
        try:
            # Get comprehensive analysis
            analysis = market_engine.analyze_coin(coin, days=30)
            
            if "error" in analysis:
                print(f"❌ Error analyzing {coin}: {analysis['error']}")
                continue
            
            # Display key results
            print(f"✅ {coin} Analysis Complete")
            print(f"   Current Price: ${analysis['current_price']:,.2f}")
            print(f"   Market Cap: ${analysis['current_price']:,.0f}")
            print(f"   Price Change 24h: {analysis['price_change_24h']:.2f}%")
            
            # Technical indicators
            tech = analysis['technical_indicators']
            print(f"   RSI: {tech['rsi_14']:.2f}")
            print(f"   SMA20: ${tech['sma_20']:.2f}")
            print(f"   SMA50: ${tech['sma_50']:.2f}")
            
            # AI Analysis
            ai_analysis = analysis['ai_analysis']
            ensemble = ai_analysis.get('ensemble_analysis', {})
            print(f"   AI Sentiment: {ensemble.get('sentiment', 'unknown')}")
            print(f"   AI Action: {ensemble.get('action', 'unknown')}")
            print(f"   AI Confidence: {ensemble.get('confidence', 0)}%")
            
            # Model agreement
            model_agreement = ensemble.get('model_agreement', {})
            print(f"   Model Agreement: {model_agreement.get('sentiment_distribution', {})}")
            
            # Final recommendation
            rec = analysis['recommendation']
            print(f"   Final Action: {rec['action']}")
            print(f"   Final Confidence: {rec['confidence']}%")
            print(f"   Position Size: {rec['position_size']}")
            print(f"   Timeframe: {rec['timeframe']}")
            
            # Strategy analysis
            strategies = analysis['evaluation_strategies']
            print(f"   DCA ROI: {strategies['dca'].get('roi_percent', 0):.2f}%")
            print(f"   Mean Reversion Z-Score: {strategies['mean_reversion'].get('z_score', 0):.2f}")
            print(f"   Grid Success Rate: {strategies['grid'].get('success_rate', 0):.2f}")
            
        except Exception as e:
            print(f"❌ Error analyzing {coin}: {str(e)}")
    
    # Test multi-coin analysis
    print(f"\n🌐 Testing Multi-Coin Market Overview...")
    print("-" * 50)
    
    try:
        overview = market_engine.analyze_multiple_coins(test_coins, days=30)
        summary = overview['market_summary']
        
        print(f"📈 Market Summary:")
        print(f"   Total Coins Analyzed: {summary['total_coins']}")
        print(f"   Bullish Coins: {summary['bullish_coins']}")
        print(f"   Bearish Coins: {summary['bearish_coins']}")
        print(f"   Neutral Coins: {summary['neutral_coins']}")
        print(f"   High Risk Coins: {summary['high_risk_coins']}")
        
        print(f"\n🏆 Top Recommended Coins:")
        for i, coin_rec in enumerate(summary['recommended_coins'][:3], 1):
            print(f"   {i}. {coin_rec['coin']} - Confidence: {coin_rec['confidence']}%")
            
    except Exception as e:
        print(f"❌ Error in market overview: {str(e)}")
    
    print(f"\n✅ Market Analysis Agent Test Complete!")

if __name__ == "__main__":
    asyncio.run(test_market_agent())
