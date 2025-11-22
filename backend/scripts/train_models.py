"""Script to train GRU models"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents.market_agent import MarketAgent
from app.agents.onchain_agent import OnChainAgent
from app.agents.gru_training_agent import GRUTrainingAgent
from app.config.data_config import DataConfig

def main():
    """Train GRU models for BTC and ETH"""
    symbols = ['BTC', 'ETH']
    
    market_agent = MarketAgent()
    onchain_agent = OnChainAgent()
    gru_agent = GRUTrainingAgent()
    
    print("=" * 60)
    print("GRU Model Training Script")
    print("=" * 60)
    DataConfig.print_split_summary()
    print()
    
    for symbol in symbols:
        print(f"\n🧠 Training GRU model for {symbol}...")
        
        try:
            # Collect data
            print(f"  → Collecting data...")
            market_token = market_agent.collect_and_process_data(symbol)
            onchain_token = onchain_agent.collect_onchain_data(symbol)
            
            # Train model
            print(f"  → Training model...")
            gru_token = gru_agent.train_model(market_token, onchain_token, symbol)
            
            print(f"    ✅ Model trained successfully!")
            print(f"    📁 Model saved to: {gru_token.model_path}")
            print(f"    📊 Test Loss: {gru_token.test_metrics['loss']:.6f}")
            print(f"    📊 Test MAE: {gru_token.test_metrics['mae']:.6f}")
            print(f"    📊 Test Accuracy: {gru_token.test_metrics['accuracy']:.2f}%")
            
        except Exception as e:
            print(f"    ❌ Error training model for {symbol}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n✅ Model training complete!")

if __name__ == "__main__":
    main()

