#!/usr/bin/env python3
"""
Simple Market Agent Starter
Starts the agent and shows analysis for multiple coins
"""

import subprocess
import time
import requests
import json
import sys
from datetime import datetime

def check_agent_running():
    """Check if the agent is already running"""
    try:
        response = requests.get("http://localhost:8000/status", timeout=5)
        return response.status_code == 200
    except:
        return False

def start_agent():
    """Start the market agent in background"""
    print("🚀 Starting Market Analysis Agent...")
    try:
        # Start the agent in background
        process = subprocess.Popen([
            "python", "market_agent.py"
        ], cwd="/home/ubuntu/andx-capstone/agents/marketing_agent")
        
        print("⏳ Waiting for agent to start...")
        time.sleep(15)  # Wait for models to load
        
        # Check if it's running
        if check_agent_running():
            print("✅ Agent started successfully!")
            return True
        else:
            print("❌ Agent failed to start")
            return False
    except Exception as e:
        print(f"❌ Error starting agent: {e}")
        return False

def analyze_coin(coin):
    """Get analysis for a specific coin"""
    try:
        response = requests.get(f"http://localhost:8000/analyze/{coin}?days=7", timeout=30)
        if response.status_code == 200:
            data = response.json()
            
            # Extract key info
            price = data.get('current_price', 0)
            change = data.get('price_change_24h', 0)
            rsi = data.get('technical_indicators', {}).get('rsi_14', 0)
            rec = data.get('recommendation', {})
            action = rec.get('action', 'unknown')
            confidence = rec.get('confidence', 0)
            trend = data.get('trend_analysis', {}).get('direction', 'unknown')
            risk = data.get('risk_assessment', {}).get('level', 'unknown')
            
            return {
                'coin': coin,
                'price': price,
                'change': change,
                'rsi': rsi,
                'action': action,
                'confidence': confidence,
                'trend': trend,
                'risk': risk
            }
        else:
            return {'coin': coin, 'error': f"HTTP {response.status_code}"}
    except Exception as e:
        return {'coin': coin, 'error': str(e)}

def display_analysis(results):
    """Display analysis results in a nice format"""
    print("\n" + "="*80)
    print("📊 CRYPTO MARKET ANALYSIS")
    print("="*80)
    print(f"🕐 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-"*80)
    
    for result in results:
        if 'error' in result:
            print(f"❌ {result['coin']}: {result['error']}")
        else:
            # Color coding for recommendations
            action_color = "🟢" if result['action'] == 'buy' else "🔴" if result['action'] == 'sell' else "🟡"
            trend_emoji = "📈" if result['trend'] == 'bullish' else "📉" if result['trend'] == 'bearish' else "➡️"
            risk_emoji = "🔴" if result['risk'] == 'high' else "🟡" if result['risk'] == 'medium' else "🟢"
            
            print(f"{action_color} {result['coin']:4} | ${result['price']:8,.2f} ({result['change']:+5.2f}%) | RSI: {result['rsi']:5.1f} | {result['action'].upper():4} ({result['confidence']:2.0f}%) | {trend_emoji} {result['trend']:7} | {risk_emoji} {result['risk']}")
    
    print("-"*80)
    print("💡 Legend: 🟢 Buy | 🔴 Sell | 🟡 Hold | 📈 Bullish | 📉 Bearish | ➡️ Neutral")
    print("⚠️  Risk: 🟢 Low | 🟡 Medium | 🔴 High")
    print("="*80)

def main():
    """Main function"""
    coins = ['BTC', 'ETH', 'SOL', 'DOGE', 'ADA']
    
    print("🎯 Market Analysis Agent - Multi-Coin Dashboard")
    print("="*50)
    
    # Check if agent is already running
    if check_agent_running():
        print("✅ Agent is already running!")
    else:
        if not start_agent():
            print("❌ Failed to start agent. Exiting.")
            sys.exit(1)
    
    print(f"\n📈 Analyzing {len(coins)} coins: {', '.join(coins)}")
    print("⏳ Fetching data...")
    
    # Analyze all coins
    results = []
    for coin in coins:
        print(f"   Analyzing {coin}...", end=" ")
        result = analyze_coin(coin)
        results.append(result)
        if 'error' not in result:
            print("✅")
        else:
            print("❌")
    
    # Display results
    display_analysis(results)
    
    print(f"\n🌐 Agent running at: http://localhost:8000")
    print("📋 Available endpoints:")
    print("   • /status - System status")
    print("   • /analyze/{coin} - Full analysis for any coin")
    print("   • /indicators/{coin} - Technical indicators only")
    print("   • /models/status - AI model status")
    print("\n🔄 Run this script again anytime to get fresh analysis!")
    print("🛑 Press Ctrl+C to stop the agent")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n🛑 Stopping agent...")
        # Kill the agent process
        subprocess.run(["pkill", "-f", "market_agent.py"])
        print("✅ Agent stopped")
    except Exception as e:
        print(f"\n❌ Error: {e}")
