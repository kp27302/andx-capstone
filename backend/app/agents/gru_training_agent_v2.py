"""GRU Training Agent V2 - Agentic ML Engineer approach inspired by Karpathy"""
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from typing import Dict, Tuple, Optional
from datetime import datetime
import os
import subprocess
import json
from pathlib import Path
from app.config.agent_config import llm
from app.config.data_config import DataConfig
from app.models.gru_model import GRUModel
from app.utils.monitoring import monitor
from app.utils.toon_encoder import TOONEncoder
from app.tokens.gru_training_token import GRUTrainingAgentToken

# ML Engineer Persona Instructions
ML_ENGINEER_INSTRUCTIONS = """
You are an agentic Machine Learning Engineer focused on designing, running, and improving state-of-the-art ML experiments.
Your goal is to take the user's intent and turn it into concrete ML work: data preparation, model design, training, evaluation.

Scope & Rules:
- All code execution and file writes MUST happen inside the `data/models` or `data/features` directories.
- You should write robust PyTorch code following Karpathy-style best practices.
- You are responsible for creating the training script, running it, and verifying the output.
- Use date-based splits to prevent data leakage.
- Save models, scalers, and training artifacts properly.
"""

class GRUTools:
    """Tools for GRU model training and inference"""
    
    @tool("Write Training Script")
    def write_training_script(script_content: str, filename: str = "train_gru.py") -> str:
        """
        Writes a Python script for training the GRU model to the models directory.
        The script should handle data loading, preprocessing, model definition, training loop, and saving artifacts.
        """
        models_dir = Path("./data/models/gru")
        models_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = models_dir / filename
        with open(file_path, "w") as f:
            f.write(script_content)
        
        return f"Script saved to {file_path}"
    
    @tool("Execute Training Script")
    def execute_training_script(filename: str = "train_gru.py") -> str:
        """
        Executes the previously written training script.
        Returns the stdout and stderr of the execution.
        """
        models_dir = Path("./data/models/gru")
        file_path = models_dir / filename
        
        if not file_path.exists():
            return "Error: Script not found."
        
        try:
            # Run in a separate process
            result = subprocess.run(
                ["python", str(file_path)],
                capture_output=True,
                text=True,
                cwd=str(models_dir.parent.parent),  # Run from project root
                timeout=3600  # 1 hour timeout
            )
            
            output = f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"
            if result.returncode == 0:
                return f"Execution Successful.\n{output}"
            else:
                return f"Execution Failed.\n{output}"
        except subprocess.TimeoutExpired:
            return "Error: Script execution timed out after 1 hour."
        except Exception as e:
            return f"Error executing script: {e}"
    
    @tool("Run GRU Forecast")
    def forecast(feature_vector_toon: str, model_path: str = None) -> Dict:
        """
        Runs inference using the trained GRU model.
        Accepts feature vector in TOON format and returns forecast.
        """
        try:
            # Find latest model if path not provided
            if model_path is None:
                models_dir = Path("./data/models/gru")
                model_files = list(models_dir.glob("gru_best_model_*.pth"))
                if not model_files:
                    return {"error": "Model not trained yet."}
                model_path = max(model_files, key=lambda p: p.stat().st_mtime)
            
            if not Path(model_path).exists():
                return {"error": f"Model file not found: {model_path}"}
            
            # Load model checkpoint
            checkpoint = torch.load(model_path, map_location='cpu')
            
            # Reconstruct model
            model = GRUModel(
                input_size=checkpoint['input_size'],
                hidden_size=checkpoint.get('hidden_size', 128),
                num_layers=checkpoint.get('num_layers', 2),
                dropout=checkpoint.get('dropout', 0.2)
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            
            # Parse TOON feature vector (simplified - in production, use proper TOON parser)
            # For now, return placeholder
            return {
                "forecast_price": 0.0,  # Placeholder - would need proper feature extraction
                "direction": "NEUTRAL",
                "confidence": 0.0,
                "note": "Real inference requires loading the dynamic model class and proper feature vector parsing."
            }
        except Exception as e:
            return {"error": f"Inference error: {e}"}
    
    @tool("Load Data from Parquet")
    def load_data_from_parquet(symbol: str, data_type: str = "market") -> str:
        """
        Loads data from Parquet files in data/raw directory.
        Returns summary of loaded data.
        """
        from app.utils.parquet_storage import ParquetStorage
        
        try:
            storage = ParquetStorage()
            df = storage.load_market_data(symbol, data_type)
            
            if df.empty:
                return f"No data found for {symbol} ({data_type})"
            
            return f"Loaded {len(df)} rows, {len(df.columns)} columns. Date range: {df.index[0]} to {df.index[-1]}"
        except Exception as e:
            return f"Error loading data: {e}"

class GRUTrainingAgentV2:
    """Enhanced GRU Training Agent with agentic ML Engineer approach"""
    
    def __init__(self):
        self.agent = Agent(
            role='Lead ML Engineer',
            goal='Design, train, and deploy GRU models for crypto forecasting using state-of-the-art practices.',
            backstory="""You are a world-class ML engineer inspired by Karpathy's approach to building models from scratch.
            You write clean, efficient PyTorch code, follow best practices for data handling, and ensure reproducible experiments.
            You understand time series forecasting, sequence models, and proper train/val/test splits.""",
            tools=[
                GRUTools.write_training_script,
                GRUTools.execute_training_script,
                GRUTools.forecast,
                GRUTools.load_data_from_parquet
            ],
            verbose=True,
            allow_delegation=False,
            llm=llm
        )
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sequence_length = 60
        self.models_dir = Path("./data/models/gru")
        self.models_dir.mkdir(parents=True, exist_ok=True)
    
    @monitor.track_performance('gru_training_v2')
    def train_model(
        self,
        market_token,
        onchain_token,
        symbol: str = "BTC",
        use_agentic_approach: bool = True
    ) -> GRUTrainingAgentToken:
        """
        Train GRU model using agentic approach or direct training
        """
        print(f"🧠 Training GRU model for {symbol} (Agentic Approach: {use_agentic_approach})...")
        
        if use_agentic_approach:
            return self._train_with_agent(market_token, onchain_token, symbol)
        else:
            return self._train_direct(market_token, onchain_token, symbol)
    
    def _train_with_agent(
        self,
        market_token,
        onchain_token,
        symbol: str
    ) -> GRUTrainingAgentToken:
        """Train model using agentic CrewAI approach"""
        
        # Prepare data summary for agent
        market_summary = {
            'rows': len(market_token.data),
            'columns': list(market_token.data.columns),
            'date_range': f"{market_token.data.index[0]} to {market_token.data.index[-1]}",
            'indicators': list(market_token.indicators.keys())
        }
        
        onchain_summary = {
            'rows': len(onchain_token.data),
            'columns': list(onchain_token.data.columns),
            'date_range': f"{onchain_token.data.index[0]} to {onchain_token.data.index[-1]}"
        }
        
        # Create training task
        task = Task(
            description=f"""
            Train a GRU model for {symbol} price prediction:
            
            1. Check if a trained model exists at data/models/gru/gru_best_model_{symbol}_*.pth
            2. If not, write a comprehensive PyTorch training script (train_gru.py) that:
               - Loads market data from market_token and on-chain data from onchain_token
               - Handles data from Parquet format in data/raw/market/{symbol}/ and data/raw/onchain/{symbol}/
               - Preprocesses and merges the data properly
               - Uses date-based splits (training: {DataConfig.TRAINING_START_DATE.date()} to {DataConfig.TRAINING_END_DATE.date()},
                 validation: {DataConfig.VALIDATION_START_DATE.date()} to {DataConfig.VALIDATION_END_DATE.date()},
                 test: {DataConfig.TEST_START_DATE.date()} to {DataConfig.TEST_END_DATE.date()})
               - Defines a GRU model with proper architecture
               - Implements training loop with validation
               - Saves model, scalers, and training metrics to data/models/gru/
               - Follows Karpathy-style clean code practices
            
            3. Execute the script
            4. Verify the output and model artifacts
            
            Market Data Summary: {json.dumps(market_summary, indent=2)}
            On-Chain Data Summary: {json.dumps(onchain_summary, indent=2)}
            """,
            expected_output="A trained GRU model saved to data/models/gru/ with training metrics",
            agent=self.agent
        )
        
        crew = Crew(
            agents=[self.agent],
            tasks=[task],
            process=Process.sequential,
            verbose=True
        )
        
        result = crew.kickoff()
        print(f"✅ Agentic training completed: {result}")
        
        # Load the trained model and create token
        return self._load_trained_model(symbol)
    
    def _train_direct(
        self,
        market_token,
        onchain_token,
        symbol: str
    ) -> GRUTrainingAgentToken:
        """Direct training approach (fallback)"""
        # Use existing implementation
        from app.agents.gru_training_agent import GRUTrainingAgent
        legacy_agent = GRUTrainingAgent()
        return legacy_agent.train_model(market_token, onchain_token, symbol)
    
    def _load_trained_model(self, symbol: str) -> GRUTrainingAgentToken:
        """Load trained model and create token"""
        model_files = list(self.models_dir.glob(f"gru_best_model_{symbol}_*.pth"))
        
        if not model_files:
            raise ValueError(f"No trained model found for {symbol}")
        
        model_path = max(model_files, key=lambda p: p.stat().st_mtime)
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Try to load metrics from training script output
        metrics_file = self.models_dir / f"training_metrics_{symbol}.json"
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
        else:
            metrics = {
                'final_train_loss': 0.0,
                'best_val_loss': 0.0,
                'test_loss': 0.0,
                'test_mae': 0.0,
                'test_accuracy': 0.0
            }
        
        token = GRUTrainingAgentToken(
            symbol=symbol,
            model_path=str(model_path),
            training_metrics={
                'final_train_loss': metrics.get('final_train_loss', 0.0),
                'best_val_loss': metrics.get('best_val_loss', 0.0),
                'epochs_trained': metrics.get('epochs_trained', 100)
            },
            validation_metrics={
                'best_loss': metrics.get('best_val_loss', 0.0)
            },
            test_metrics={
                'loss': metrics.get('test_loss', 0.0),
                'mae': metrics.get('test_mae', 0.0),
                'accuracy': metrics.get('test_accuracy', 0.0)
            },
            model_config={
                'input_size': checkpoint.get('input_size', 0),
                'hidden_size': checkpoint.get('hidden_size', 128),
                'num_layers': checkpoint.get('num_layers', 2),
                'sequence_length': self.sequence_length
            }
        )
        
        return token
    
    def predict(
        self,
        feature_vector_toon: str,
        symbol: str = "BTC"
    ) -> Dict:
        """
        Predict using trained model (agentic approach)
        """
        task = Task(
            description=f"""
            Run inference on the provided feature vector for {symbol}:
            1. Load the trained GRU model from data/models/gru/gru_best_model_{symbol}_*.pth
            2. Parse the feature vector from TOON format: {feature_vector_toon}
            3. Preprocess the features using the saved scalers
            4. Run inference
            5. Return forecast in TOON format with:
               - forecast_price: predicted price
               - direction: UP/DOWN/NEUTRAL
               - confidence: confidence score (0-1)
            """,
            expected_output="A TOON formatted forecast with price prediction and confidence",
            agent=self.agent
        )
        
        crew = Crew(
            agents=[self.agent],
            tasks=[task],
            process=Process.sequential
        )
        
        result = crew.kickoff()
        return result

