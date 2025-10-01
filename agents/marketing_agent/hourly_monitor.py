#!/usr/bin/env python3
"""
Hourly BTC Analysis Monitor
Fetches BTC analysis every hour and logs the results
"""

import requests
import json
import time
from datetime import datetime
import os

def fetch_btc_analysis():
    """Fetch BTC analysis from the market agent API"""
    try:
        response = requests.get("http://localhost:8000/analyze/BTC?days=7", timeout=30)
        if response.status_code == 200:
            data = response.json()
            
            # Extract key information
            timestamp = data.get('timestamp', '')
            price = data.get('current_price', 0)
            price_change = data.get('price_change_24h', 0)
            rsi = data.get('technical_indicators', {}).get('rsi_14', 0)
            recommendation = data.get('recommendation', {})
            action = recommendation.get('action', 'unknown')
            confidence = recommendation.get('confidence', 0)
            
            # Create summary
            summary = {
                "timestamp": timestamp,
                "price": round(price, 2),
                "price_change_24h": round(price_change, 2),
                "rsi": round(rsi, 2),
                "recommendation": action,
                "confidence": confidence,
                "trend": data.get('trend_analysis', {}).get('direction', 'unknown'),
                "risk_level": data.get('risk_assessment', {}).get('level', 'unknown')
            }
            
            return summary, data
        else:
            return None, f"API Error: {response.status_code}"
    except Exception as e:
        return None, f"Request failed: {str(e)}"

def log_analysis(summary, full_data=None):
    """Log the analysis to files"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Log summary to console and file
    log_entry = f"[{timestamp}] BTC: ${summary['price']:,.2f} ({summary['price_change_24h']:+.2f}%) | RSI: {summary['rsi']:.1f} | {summary['recommendation'].upper()} ({summary['confidence']}%) | {summary['trend']} | Risk: {summary['risk_level']}"
    print(log_entry)
    
    # Append to hourly log file
    with open("/home/ubuntu/andx-capstone/agents/marketing_agent/hourly_btc_summary.log", "a") as f:
        f.write(log_entry + "\n")
    
    # Append full data to detailed log file
    if full_data:
        with open("/home/ubuntu/andx-capstone/agents/marketing_agent/hourly_btc_detailed.log", "a") as f:
            f.write(f"\n=== {timestamp} ===\n")
            f.write(json.dumps(full_data, indent=2))
            f.write("\n")

def main():
    """Main monitoring loop"""
    print("🚀 Starting Hourly BTC Analysis Monitor")
    print("Press Ctrl+C to stop")
    print("-" * 80)
    
    try:
        while True:
            summary, full_data = fetch_btc_analysis()
            
            if summary:
                log_analysis(summary, full_data)
            else:
                error_msg = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ERROR: {full_data}"
                print(error_msg)
                with open("/home/ubuntu/andx-capstone/agents/marketing_agent/hourly_btc_summary.log", "a") as f:
                    f.write(error_msg + "\n")
            
            # Wait for next hour (3600 seconds)
            print(f"⏰ Waiting 1 hour until next analysis...")
            time.sleep(3600)
            
    except KeyboardInterrupt:
        print("\n🛑 Monitoring stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
