#!/usr/bin/env python3
"""
Trading Agent Demo Script
Shows the trading agent working with quick analysis
"""

import requests
import json
import time
from datetime import datetime

TRADING_AGENT_URL = "http://localhost:8002"

def demo_trading_agent():
    """Demo the trading agent functionality"""
    print("🤖 Trading Agent Demo")
    print("=" * 50)
    print(f"🕐 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Check status
    print("📊 Checking Trading Agent Status...")
    try:
        response = requests.get(f"{TRADING_AGENT_URL}/status", timeout=5)
        if response.status_code == 200:
            status = response.json()
            print(f"✅ Status: {status['status']}")
            print(f"📋 Supported Coins: {', '.join(status['supported_coins'][:5])}...")
            print(f"🧠 Model: {status['model']}")
        else:
            print(f"❌ Status check failed: {response.status_code}")
            return
    except Exception as e:
        print(f"❌ Status check failed: {e}")
        return
    
    print()
    
    # Demo portfolio
    print("💼 Current Portfolio...")
    try:
        response = requests.get(f"{TRADING_AGENT_URL}/portfolio", timeout=10)
        if response.status_code == 200:
            portfolio = response.json()
            print(f"💰 Total Value: ${portfolio.get('total_value', 0):,.2f}")
            print(f"📈 Total Return: {portfolio.get('total_return', 0):.2f}%")
            print(f"📊 Positions: {portfolio.get('position_count', 0)}")
            
            for position in portfolio.get('positions', [])[:3]:
                print(f"   {position['coin']}: {position['amount']:.4f} @ ${position['avg_cost']:,.2f}")
        else:
            print(f"❌ Portfolio fetch failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Portfolio fetch failed: {e}")
    
    print()
    
    # Demo recent decisions
    print("📋 Recent Trading Decisions...")
    try:
        response = requests.get(f"{TRADING_AGENT_URL}/decisions/BTC?limit=3", timeout=10)
        if response.status_code == 200:
            data = response.json()
            decisions = data.get('decisions', [])
            
            print(f"Found {len(decisions)} recent BTC decisions:")
            for decision in decisions:
                timestamp = decision.get('timestamp', 'N/A')[:19]
                decision_type = decision.get('decision', 'N/A')
                confidence = decision.get('confidence', 'N/A')
                reasoning = decision.get('reasoning', 'N/A')[:50]
                print(f"   {timestamp}: {decision_type.upper()} ({confidence}%) - {reasoning}...")
        else:
            print(f"❌ Recent decisions failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Recent decisions failed: {e}")
    
    print()
    
    # Demo performance metrics
    print("📈 Performance Metrics...")
    try:
        response = requests.get(f"{TRADING_AGENT_URL}/performance", timeout=10)
        if response.status_code == 200:
            performance = response.json()
            print(f"📊 Total Decisions: {performance.get('total_decisions', 0)}")
            print(f"⚡ Executed Trades: {performance.get('executed_trades', 0)}")
            print(f"🟢 Buy Trades: {performance.get('buy_trades', 0)}")
            print(f"🔴 Sell Trades: {performance.get('sell_trades', 0)}")
            print(f"🎯 Avg Confidence: {performance.get('average_confidence', 0)}%")
            print(f"📈 Execution Rate: {performance.get('execution_rate', 0):.1f}%")
        else:
            print(f"❌ Performance metrics failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Performance metrics failed: {e}")
    
    print()
    print("=" * 50)
    print("✅ Trading Agent Demo Completed!")
    print()
    print("🌐 API Endpoints:")
    print("   • GET /status - System status")
    print("   • GET /analyze/{coin} - Analyze coin for trading")
    print("   • GET /portfolio - Current portfolio")
    print("   • GET /performance - Performance metrics")
    print("   • GET /decisions/{coin} - Recent decisions")
    print("   • POST /execute-trade - Execute trades")
    print()
    print("📚 Documentation: http://localhost:8002/docs")

if __name__ == "__main__":
    demo_trading_agent()

