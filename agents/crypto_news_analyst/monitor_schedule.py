#!/usr/bin/env python3
"""
Monitor the 30-minute schedule of the crypto sentiment agent
"""
import requests
import json
from datetime import datetime, timedelta
import time

def check_agent_status():
    """Check if agent is running and get schedule info"""
    try:
        response = requests.get("http://localhost:8001/status", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return data
        else:
            return None
    except Exception as e:
        print(f"Error checking agent status: {e}")
        return None

def check_recent_jobs():
    """Check recent scheduled jobs from logs"""
    import subprocess
    try:
        result = subprocess.run([
            "grep", "-E", "Starting scheduled data processing job", 
            "logs/crypto_sentiment.log"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            recent_jobs = lines[-5:] if lines else []
            return recent_jobs
        return []
    except Exception as e:
        print(f"Error checking logs: {e}")
        return []

def analyze_schedule_timing():
    """Analyze if jobs are running every 30 minutes"""
    jobs = check_recent_jobs()
    if len(jobs) < 2:
        print("❌ Not enough job data to analyze timing")
        return
    
    print("📊 Recent Scheduled Jobs:")
    for i, job in enumerate(jobs[-5:], 1):
        print(f"  {i}. {job}")
    
    # Parse timestamps and check intervals
    timestamps = []
    for job in jobs:
        try:
            # Extract timestamp from log line
            timestamp_str = job.split('|')[0].strip()
            dt = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S")
            timestamps.append(dt)
        except Exception as e:
            print(f"Error parsing timestamp: {e}")
    
    if len(timestamps) >= 2:
        print(f"\n⏰ Schedule Analysis:")
        for i in range(1, len(timestamps)):
            diff = timestamps[i] - timestamps[i-1]
            minutes = diff.total_seconds() / 60
            status = "✅" if 25 <= minutes <= 35 else "⚠️"
            print(f"  {status} Interval {i}: {minutes:.1f} minutes")
        
        avg_interval = sum((timestamps[i] - timestamps[i-1]).total_seconds() for i in range(1, len(timestamps))) / (len(timestamps) - 1) / 60
        print(f"\n📈 Average interval: {avg_interval:.1f} minutes")
        
        if 25 <= avg_interval <= 35:
            print("✅ Schedule is running approximately every 30 minutes")
        else:
            print("⚠️ Schedule timing is irregular")

def main():
    print("🔍 Crypto Sentiment Agent Schedule Monitor")
    print("=" * 50)
    
    # Check agent status
    status = check_agent_status()
    if status:
        print("✅ Agent Status: RUNNING")
        scheduler = status.get('scheduler', {})
        if scheduler.get('is_running'):
            print("✅ Scheduler: ACTIVE")
            job = scheduler.get('job', {})
            if job.get('next_run_time'):
                next_run = job['next_run_time']
                print(f"⏰ Next run: {next_run}")
            print(f"📊 Processed: {scheduler.get('processor_stats', {}).get('processed_count', 0)} items")
            print(f"❌ Errors: {scheduler.get('processor_stats', {}).get('error_count', 0)}")
        else:
            print("❌ Scheduler: INACTIVE")
    else:
        print("❌ Agent Status: NOT RUNNING")
    
    print("\n" + "=" * 50)
    analyze_schedule_timing()
    
    print("\n" + "=" * 50)
    print("💡 To monitor continuously, run: watch -n 60 python monitor_schedule.py")

if __name__ == "__main__":
    main()
