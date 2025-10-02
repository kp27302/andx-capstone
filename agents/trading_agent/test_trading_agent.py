#!/usr/bin/env python3
"""
Test script for Trading Agent
Tests various components and integrations
"""

import requests
import json
import time
from datetime import datetime

# Configuration
TRADING_AGENT_URL = "http://localhost:8002"
MARKET_AGENT_URL = "http://localhost:8000"
NEWS_AGENT_URL = "http://localhost:8001"

def test_service_availability():
    """Test if all required services are running"""
    print("🔍 Testing service availability...")
    
    services = {
        "Trading Agent": TRADING_AGENT_URL,
        "Market Agent": MARKET_AGENT_URL,
        "News Agent": NEWS_AGENT_URL
    }
    
    for service_name, url in services.items():
        try:
            response = requests.get(f"{url}/status", timeout=5)
            if response.status_code == 200:
                print(f"✅ {service_name}: Running")
            else:
                print(f"⚠️ {service_name}: Responding but status {response.status_code}")
        except requests.exceptions.RequestException as e:
            print(f"❌ {service_name}: Not available - {e}")
    
    print()

def test_trading_analysis():
    """Test trading analysis for different coins"""
    print("📊 Testing trading analysis...")
    
    test_coins = ["BTC", "ETH", "SOL"]
    
    for coin in test_coins:
        print(f"\n🔍 Analyzing {coin}...")
        try:
            response = requests.get(f"{TRADING_AGENT_URL}/analyze/{coin}", timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                
                print(f"   Decision: {data.get('decision', 'N/A').upper()}")
                print(f"   Confidence: {data.get('confidence', 'N/A')}%")
                print(f"   Risk Level: {data.get('risk_level', 'N/A')}")
                print(f"   Position Size: {data.get('position_size', 'N/A')}")
                print(f"   Reasoning: {data.get('reasoning', 'N/A')[:100]}...")
                
                # Check if we have market and news data
                has_market = 'market_analysis' in data and data['market_analysis']
                has_news = 'news_analysis' in data and data['news_analysis']
                
                print(f"   Market Data: {'✅' if has_market else '❌'}")
                print(f"   News Data: {'✅' if has_news else '❌'}")
                
            else:
                print(f"   ❌ Analysis failed: HTTP {response.status_code}")
                print(f"   Response: {response.text}")
                
        except Exception as e:
            print(f"   ❌ Analysis failed: {e}")
    
    print()

def test_portfolio_operations():
    """Test portfolio operations"""
    print("💼 Testing portfolio operations...")
    
    try:
        # Get portfolio
        response = requests.get(f"{TRADING_AGENT_URL}/portfolio", timeout=10)
        
        if response.status_code == 200:
            portfolio = response.json()
            print(f"   Portfolio Value: ${portfolio.get('total_value', 0):,.2f}")
            print(f"   Total Return: {portfolio.get('total_return', 0):.2f}%")
            print(f"   Positions: {portfolio.get('position_count', 0)}")
            
            for position in portfolio.get('positions', [])[:3]:  # Show first 3
                print(f"   {position['coin']}: {position['amount']:.4f} @ ${position['avg_cost']:,.2f}")
        else:
            print(f"   ❌ Portfolio fetch failed: HTTP {response.status_code}")
            
    except Exception as e:
        print(f"   ❌ Portfolio operations failed: {e}")
    
    print()

def test_performance_metrics():
    """Test performance metrics"""
    print("📈 Testing performance metrics...")
    
    try:
        response = requests.get(f"{TRADING_AGENT_URL}/performance", timeout=10)
        
        if response.status_code == 200:
            performance = response.json()
            print(f"   Total Decisions: {performance.get('total_decisions', 0)}")
            print(f"   Executed Trades: {performance.get('executed_trades', 0)}")
            print(f"   Buy Trades: {performance.get('buy_trades', 0)}")
            print(f"   Sell Trades: {performance.get('sell_trades', 0)}")
            print(f"   Avg Confidence: {performance.get('average_confidence', 0)}%")
            print(f"   Execution Rate: {performance.get('execution_rate', 0):.1f}%")
        else:
            print(f"   ❌ Performance metrics failed: HTTP {response.status_code}")
            
    except Exception as e:
        print(f"   ❌ Performance metrics failed: {e}")
    
    print()

def test_multiple_coin_analysis():
    """Test analysis of multiple coins"""
    print("🪙 Testing multiple coin analysis...")
    
    coins = ["BTC", "ETH", "ADA"]
    
    try:
        response = requests.post(
            f"{TRADING_AGENT_URL}/analyze-multiple",
            json=coins,
            timeout=60
        )
        
        if response.status_code == 200:
            results = response.json()
            print("   Results:")
            for coin, result in results.get('results', {}).items():
                status = result.get('status', 'unknown')
                print(f"   {coin}: {status}")
        else:
            print(f"   ❌ Multiple analysis failed: HTTP {response.status_code}")
            
    except Exception as e:
        print(f"   ❌ Multiple analysis failed: {e}")
    
    print()

def test_recent_decisions():
    """Test getting recent decisions"""
    print("📋 Testing recent decisions...")
    
    try:
        response = requests.get(f"{TRADING_AGENT_URL}/decisions/BTC?limit=5", timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            decisions = data.get('decisions', [])
            
            print(f"   Found {len(decisions)} recent BTC decisions:")
            for decision in decisions[:3]:  # Show first 3
                timestamp = decision.get('timestamp', 'N/A')
                decision_type = decision.get('decision', 'N/A')
                confidence = decision.get('confidence', 'N/A')
                print(f"   {timestamp}: {decision_type.upper()} ({confidence}%)")
        else:
            print(f"   ❌ Recent decisions failed: HTTP {response.status_code}")
            
    except Exception as e:
        print(f"   ❌ Recent decisions failed: {e}")
    
    print()

def run_comprehensive_test():
    """Run all tests"""
    print("🚀 Trading Agent Comprehensive Test Suite")
    print("=" * 50)
    print(f"🕐 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Run all tests
    test_service_availability()
    test_trading_analysis()
    test_portfolio_operations()
    test_performance_metrics()
    test_multiple_coin_analysis()
    test_recent_decisions()
    
    print("=" * 50)
    print("✅ Test suite completed!")
    print("\n📋 Summary:")
    print("   - Service availability checked")
    print("   - Trading analysis tested")
    print("   - Portfolio operations tested")
    print("   - Performance metrics tested")
    print("   - Multiple coin analysis tested")
    print("   - Recent decisions tested")

if __name__ == "__main__":
    run_comprehensive_test()
