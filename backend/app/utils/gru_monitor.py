"""GRU Model Monitor - Continuous monitoring and auto-retraining"""
import asyncio
from datetime import datetime, timedelta
from typing import Optional
from app.agents.agentic_gru_system import AgenticGRUSystem, ACCURACY_THRESHOLD
from app.config.settings import GRU_MODEL_DIR
from pathlib import Path
import json

class GRUMonitor:
    """Monitors GRU model accuracy and triggers auto-retraining"""
    
    def __init__(self):
        self.agentic_system = AgenticGRUSystem()
        self.monitoring_active = False
        self.check_interval_seconds = 3600  # Check every hour
    
    async def start_monitoring(
        self,
        symbol: str,
        get_market_token_fn,
        get_onchain_token_fn,
        get_news_token_fn
    ):
        """Start continuous monitoring for a symbol"""
        self.monitoring_active = True
        print(f"🔍 Starting GRU monitoring for {symbol}...")
        
        while self.monitoring_active:
            try:
                # Get latest tokens
                market_token = get_market_token_fn(symbol)
                onchain_token = get_onchain_token_fn(symbol)
                news_token = get_news_token_fn(symbol)
                
                # Check and adapt
                result = self.agentic_system.monitor_and_adapt(
                    symbol, market_token, onchain_token, news_token
                )
                
                if result:
                    print(f"✅ Auto-retrained model for {symbol} due to accuracy/adaptation needs")
                
                await asyncio.sleep(self.check_interval_seconds)
                
            except Exception as e:
                print(f"⚠️ Error in GRU monitoring: {e}")
                await asyncio.sleep(60)  # Wait 1 minute before retry
    
    def stop_monitoring(self):
        """Stop monitoring"""
        self.monitoring_active = False
        print("🛑 GRU monitoring stopped")
    
    def check_accuracy_now(self, symbol: str) -> dict:
        """Check current model accuracy immediately"""
        model_files = list(GRU_MODEL_DIR.glob(f"gru_best_model_{symbol}_*.pth"))
        if not model_files:
            return {
                "accuracy": 0.0,
                "needs_retraining": True,
                "reason": "No model found"
            }
        
        model_path = max(model_files, key=lambda p: p.stat().st_mtime)
        metrics_file = GRU_MODEL_DIR / f"training_metrics_{symbol}.json"
        
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
            
            accuracy = metrics.get('test_accuracy', 0.0)
            return {
                "accuracy": accuracy,
                "needs_retraining": accuracy < ACCURACY_THRESHOLD,
                "reason": f"Accuracy {accuracy:.2f}% < {ACCURACY_THRESHOLD}%" if accuracy < ACCURACY_THRESHOLD else "Accuracy acceptable",
                "test_loss": metrics.get('test_loss', 0.0),
                "test_mae": metrics.get('test_mae', 0.0)
            }
        
        return {
            "accuracy": 0.0,
            "needs_retraining": True,
            "reason": "Metrics file not found"
        }

