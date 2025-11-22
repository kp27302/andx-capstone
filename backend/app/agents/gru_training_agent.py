"""GRU Training Agent - Trains GRU model on market and on-chain data"""
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import Dict, Tuple, Optional
from datetime import datetime
import os
import subprocess
import json
from pathlib import Path
from app.config.agent_config import llm
from app.config.data_config import DataConfig
from app.config.settings import GRU_MODEL_DIR, get_model_path, get_scaler_path

# Import agentic system for adaptive learning (lazy import to avoid circular dependency)
AGENTIC_SYSTEM_AVAILABLE = False
def _get_agentic_system():
    """Lazy import of agentic system"""
    try:
        from app.agents.agentic_gru_system import AgenticGRUSystem
        return AgenticGRUSystem, True
    except ImportError:
        return None, False
from app.config.skills_config import get_skills_config
from app.models.gru_model import GRUModel
from app.utils.monitoring import monitor
from app.utils.toon_encoder import TOONEncoder
from app.tokens.gru_training_token import GRUTrainingAgentToken

class TimeSeriesDataset(Dataset):
    """Dataset for time series sequences"""
    def __init__(self, sequences, targets):
        self.sequences = sequences
        self.targets = targets
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.sequences[idx]), torch.FloatTensor([self.targets[idx]])

class GRUTools:
    """Tools for GRU model training and inference (Karpathy-style)"""
    
    @tool("Write Training Script")
    def write_training_script(script_content: str, filename: str = "train_gru.py") -> str:
        """Writes a Python script for training the GRU model"""
        file_path = GRU_MODEL_DIR / filename
        with open(file_path, "w") as f:
            f.write(script_content)
        return f"Script saved to {file_path}"
    
    @tool("Execute Training Script")
    def execute_training_script(filename: str = "train_gru.py") -> str:
        """Executes the training script"""
        file_path = GRU_MODEL_DIR / filename
        if not file_path.exists():
            return "Error: Script not found."
        
        try:
            result = subprocess.run(
                ["python", str(file_path)],
                capture_output=True,
                text=True,
                cwd=str(GRU_MODEL_DIR.parent.parent),
                timeout=3600
            )
            output = f"STDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"
            if result.returncode == 0:
                return f"Execution Successful.\n{output}"
            else:
                return f"Execution Failed.\n{output}"
        except subprocess.TimeoutExpired:
            return "Error: Script execution timed out."
        except Exception as e:
            return f"Error executing script: {e}"
    
    @tool("Load Data from Parquet")
    def load_data_from_parquet(symbol: str, data_type: str = "market") -> str:
        """Loads data from Parquet files"""
        from app.utils.parquet_storage import ParquetStorage
        try:
            storage = ParquetStorage()
            df = storage.load_market_data(symbol, data_type)
            if df.empty:
                return f"No data found for {symbol} ({data_type})"
            return f"Loaded {len(df)} rows, {len(df.columns)} columns. Date range: {df.index[0]} to {df.index[-1]}"
        except Exception as e:
            return f"Error loading data: {e}"

class GRUTrainingAgent:
    """GRU model training agent with scientific skills integration and agentic approach"""
    
    def __init__(self, use_agentic: bool = False, enable_adaptive: bool = False):
        self.use_agentic = use_agentic
        self.enable_adaptive = enable_adaptive
        self.agentic_system = None
        self._agentic_system_available = False
        self.agent = Agent(
            role='Lead ML Engineer' if use_agentic else 'GRU Model Trainer',
            goal='Design, train, and deploy GRU models for crypto forecasting using state-of-the-art practices' if use_agentic else 'Train, validate, and optimize GRU models for price prediction',
            backstory="""You are a world-class ML engineer inspired by Karpathy's approach. You write clean, efficient PyTorch code,
            follow best practices for data handling, and ensure reproducible experiments. You understand time series forecasting,
            sequence models, and proper train/val/test splits.""" if use_agentic else """You are an expert deep learning engineer specializing in time series forecasting.
            You prepare data, train GRU models, validate performance, and ensure models generalize well
            to unseen data. You use date-based splits to prevent data leakage. You leverage scientific
            skills for advanced data preprocessing and model optimization.""",
            tools=[GRUTools.write_training_script, GRUTools.execute_training_script, GRUTools.load_data_from_parquet] if use_agentic else [],
            llm=llm,
            verbose=True,
            allow_delegation=not use_agentic
        )
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sequence_length = 60
        self.skills_config = get_skills_config()
    
    @monitor.track_performance('gru_training')
    def train_model(
        self,
        market_token,
        onchain_token,
        symbol: str = "BTC",
        use_agentic_approach: Optional[bool] = None,
        news_token=None,
        enable_adaptive_learning: Optional[bool] = None
    ) -> GRUTrainingAgentToken:
        """Train GRU model on market and on-chain data"""
        if use_agentic_approach is None:
            use_agentic_approach = self.use_agentic
        
        if enable_adaptive_learning is None:
            enable_adaptive_learning = self.enable_adaptive
        
        print(f"🧠 Training GRU model for {symbol} (Agentic: {use_agentic_approach}, Adaptive: {enable_adaptive_learning})...")
        
        # Use fully agentic adaptive system if enabled
        if enable_adaptive_learning:
            if self.agentic_system is None:
                AgenticSystem, available = _get_agentic_system()
                if available:
                    self.agentic_system = AgenticSystem()
                    self._agentic_system_available = True
                else:
                    print("⚠️ Agentic system not available, falling back to standard training")
                    enable_adaptive_learning = False
            
            if self.agentic_system:
                return self.agentic_system.train_with_adaptive_learning(
                    market_token, onchain_token, news_token or type('obj', (object,), {'articles': []})(), symbol
                )
        
        if use_agentic_approach:
            return self._train_with_agent(market_token, onchain_token, symbol)
        
        # Check for available scientific skills
        if self.skills_config.skills_available:
            print("📚 Using scientific skills for enhanced training...")
            relevant_skills = self.skills_config.get_trading_relevant_skills()
            if relevant_skills:
                print(f"  Available skills: {', '.join(relevant_skills.keys())}")
        
        # Prepare data (EXCLUDE sentiment)
        X_train, y_train, X_val, y_val, X_test, y_test, scalers = self._prepare_data(
            market_token, onchain_token
        )
        
        if len(X_train) == 0:
            raise ValueError("Training data is empty. Check data configuration.")
        
        # Initialize model
        input_size = X_train.shape[2]
        model = GRUModel(
            input_size=input_size,
            hidden_size=128,
            num_layers=2,
            dropout=0.2
        ).to(self.device)
        
        # Training setup
        criterion = nn.MSELoss()
        optimizer = optim.Adam(
            model.parameters(), 
            lr=0.001,
            weight_decay=1e-5  # L2 regularization to prevent overfitting
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        # Early stopping
        from app.utils.early_stopping import EarlyStopping
        early_stopping = EarlyStopping(patience=10, min_delta=0.0001, mode='min')
        
        # Create data loaders
        train_dataset = TimeSeriesDataset(X_train, y_train)
        val_dataset = TimeSeriesDataset(X_val, y_val)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        
        # Training loop
        best_val_loss = float('inf')
        best_model_state = None
        training_history = []
        overfitting_warnings = []
        
        epochs = 100
        for epoch in range(epochs):
            # Training
            model.train()
            train_loss = 0.0
            for sequences, targets in train_loader:
                sequences, targets = sequences.to(self.device), targets.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(sequences)
                loss = criterion(outputs, targets)
                loss.backward()
                
                # Gradient clipping to prevent exploding gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                train_loss += loss.item()
            
            # Validation
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for sequences, targets in val_loader:
                    sequences, targets = sequences.to(self.device), targets.to(self.device)
                    outputs = model(sequences)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item()
            
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            
            # Train/Val loss gap monitoring (overfitting detection)
            train_val_gap = train_loss - val_loss
            if train_val_gap > 0.01:  # Large gap indicates overfitting
                overfitting_warnings.append({
                    'epoch': epoch + 1,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'gap': train_val_gap
                })
                if len(overfitting_warnings) > 3:  # Multiple warnings
                    print(f"⚠️ Overfitting detected! Train-Val gap: {train_val_gap:.6f}")
            
            scheduler.step(val_loss)
            training_history.append({
                'epoch': epoch, 
                'train_loss': train_loss, 
                'val_loss': val_loss,
                'train_val_gap': train_val_gap
            })
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
            
            # Early stopping check
            if early_stopping(val_loss, model.state_dict()):
                print(f"Early stopping at epoch {epoch+1}/{epochs}")
                print(f"Best validation loss: {best_val_loss:.6f}")
                break
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, Gap: {train_val_gap:.6f}")
        
        # Load best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        elif early_stopping.get_best_weights() is not None:
            model.load_state_dict(early_stopping.get_best_weights())
        
        # Test evaluation
        test_loss, test_mae, test_accuracy = self._evaluate_model(model, X_test, y_test)
        
        # Save model
        model_path = GRU_MODEL_DIR / f"gru_best_model_{symbol}_{input_size}.pth"
        torch.save({
            'model_state_dict': model.state_dict(),
            'input_size': input_size,
            'hidden_size': 128,
            'num_layers': 2,
            'dropout': 0.2,
            'scalers': scalers
        }, str(model_path))
        
        # Create token
        # Calculate overfitting metrics
        final_gap = training_history[-1].get('train_val_gap', 0.0) if training_history else 0.0
        
        token = GRUTrainingAgentToken(
            symbol=symbol,
            model_path=model_path,
            training_metrics={
                'final_train_loss': training_history[-1]['train_loss'] if training_history else 0.0,
                'best_val_loss': best_val_loss,
                'epochs_trained': len(training_history),
                'epochs_planned': epochs,
                'early_stopped': early_stopping.early_stop,
                'overfitting_warnings': len(overfitting_warnings),
                'final_train_val_gap': final_gap
            },
            validation_metrics={
                'best_loss': best_val_loss
            },
            test_metrics={
                'loss': test_loss,
                'mae': test_mae,
                'accuracy': test_accuracy
            },
            model_config={
                'input_size': input_size,
                'hidden_size': 128,
                'num_layers': 2,
                'sequence_length': self.sequence_length
            }
        )
        
        print(f"✅ Model training complete. Test Loss: {test_loss:.6f}, Test MAE: {test_mae:.6f}")
        
        return token
    
    def _train_with_agent(
        self,
        market_token,
        onchain_token,
        symbol: str
    ) -> GRUTrainingAgentToken:
        """Train model using agentic CrewAI approach (Karpathy-style)"""
        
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
            
            1. Check if a trained model exists at {GRU_MODEL_DIR}/gru_best_model_{symbol}_*.pth
            2. If not, write a comprehensive PyTorch training script (train_gru.py) that:
               - Loads market data and on-chain data
               - Handles data from Parquet format in data/raw/market/{symbol}/ and data/raw/onchain/{symbol}/
               - Preprocesses and merges the data properly
               - Uses date-based splits (training: {DataConfig.TRAINING_START_DATE.date()} to {DataConfig.TRAINING_END_DATE.date()},
                 validation: {DataConfig.VALIDATION_START_DATE.date()} to {DataConfig.VALIDATION_END_DATE.date()},
                 test: {DataConfig.TEST_START_DATE.date()} to {DataConfig.TEST_END_DATE.date()})
               - Defines a GRU model with proper architecture (hidden_size=128, num_layers=2, dropout=0.2)
               - Implements training loop with validation, early stopping, and learning rate scheduling
               - Saves model, scalers, and training metrics to {GRU_MODEL_DIR}/
               - Follows Karpathy-style clean code practices
               - Uses the existing GRUModel class from app.models.gru_model
            
            3. Execute the script
            4. Verify the output and model artifacts
            
            Market Data Summary: {json.dumps(market_summary, indent=2, default=str)}
            On-Chain Data Summary: {json.dumps(onchain_summary, indent=2, default=str)}
            """,
            expected_output=f"A trained GRU model saved to {GRU_MODEL_DIR}/ with training metrics",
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
    
    def _load_trained_model(self, symbol: str) -> GRUTrainingAgentToken:
        """Load trained model and create token"""
        model_files = list(GRU_MODEL_DIR.glob(f"gru_best_model_{symbol}_*.pth"))
        
        if not model_files:
            raise ValueError(f"No trained model found for {symbol}")
        
        model_path = max(model_files, key=lambda p: p.stat().st_mtime)
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Try to load metrics from training script output
        metrics_file = GRU_MODEL_DIR / f"training_metrics_{symbol}.json"
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
        else:
            metrics = {
                'final_train_loss': 0.0,
                'best_val_loss': 0.0,
                'test_loss': 0.0,
                'test_mae': 0.0,
                'test_accuracy': 0.0,
                'epochs_trained': 100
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
    
    def _prepare_data(
        self,
        market_token,
        onchain_token
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Prepare data with date-based splits - EXCLUDES sentiment, only uses market and on-chain data"""
        # Combine market and on-chain data
        market_df = market_token.data.copy()
        onchain_df = onchain_token.data.copy()
        
        # Merge on index (timestamp)
        combined_df = market_df.join(onchain_df, how='inner', rsuffix='_onchain')
        
        # Add indicators
        for indicator_name, indicator_series in market_token.indicators.items():
            combined_df[f'indicator_{indicator_name}'] = indicator_series
        
        # EXCLUDE sentiment columns
        sentiment_cols = [col for col in combined_df.columns if 'sentiment' in col.lower()]
        if sentiment_cols:
            combined_df = combined_df.drop(columns=sentiment_cols)
            print(f"🚫 Excluded sentiment columns from training: {sentiment_cols}")
        
        # Remove NaN rows
        combined_df = combined_df.dropna()
        
        if combined_df.empty:
            raise ValueError("No valid data after combining market and on-chain data")
        
        # Date-based split
        train_start = DataConfig.TRAINING_START_DATE
        train_end = DataConfig.TRAINING_END_DATE
        val_start = DataConfig.VALIDATION_START_DATE
        val_end = DataConfig.VALIDATION_END_DATE
        test_start = DataConfig.TEST_START_DATE
        test_end = DataConfig.TEST_END_DATE
        
        train_df = combined_df[(combined_df.index >= train_start) & (combined_df.index <= train_end)]
        val_df = combined_df[(combined_df.index >= val_start) & (combined_df.index <= val_end)]
        test_df = combined_df[(combined_df.index >= test_start) & (combined_df.index <= test_end)]
        
        if len(train_df) == 0:
            raise ValueError("Training split is empty. Check DataConfig dates.")
        if len(val_df) == 0:
            raise ValueError("Validation split is empty. Check DataConfig dates.")
        if len(test_df) == 0:
            raise ValueError("Test split is empty. Check DataConfig dates.")
        
        # Prepare features (EXCLUDE sentiment - only use market and on-chain data)
        feature_cols = [col for col in combined_df.columns if 'sentiment' not in col.lower()]
        # Double-check: remove any sentiment-related columns
        feature_cols = [col for col in feature_cols if 'sentiment' not in col.lower()]
        target_col = 'close'
        
        print(f"📊 Using {len(feature_cols)} features (market & on-chain only, sentiment excluded)")
        
        # Scale features
        scaler_X = MinMaxScaler()
        scaler_y = MinMaxScaler()
        
        X_train = scaler_X.fit_transform(train_df[feature_cols])
        y_train = scaler_y.fit_transform(train_df[[target_col]]).flatten()
        
        X_val = scaler_X.transform(val_df[feature_cols])
        y_val = scaler_y.transform(val_df[[target_col]]).flatten()
        
        X_test = scaler_X.transform(test_df[feature_cols])
        y_test = scaler_y.transform(test_df[[target_col]]).flatten()
        
        # Create sequences
        X_train_seq, y_train_seq = self._create_sequences(X_train, y_train)
        X_val_seq, y_val_seq = self._create_sequences(X_val, y_val)
        X_test_seq, y_test_seq = self._create_sequences(X_test, y_test)
        
        scalers = {
            'X': scaler_X,
            'y': scaler_y,
            'feature_cols': feature_cols
        }
        
        return X_train_seq, y_train_seq, X_val_seq, y_val_seq, X_test_seq, y_test_seq, scalers
    
    def _create_sequences(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for time series"""
        sequences = []
        targets = []
        
        for i in range(len(X) - self.sequence_length):
            sequences.append(X[i:i+self.sequence_length])
            targets.append(y[i+self.sequence_length])
        
        return np.array(sequences), np.array(targets)
    
    def _evaluate_model(self, model, X_test, y_test) -> Tuple[float, float, float]:
        """Evaluate model on test set"""
        model.eval()
        test_dataset = TimeSeriesDataset(X_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        criterion = nn.MSELoss()
        total_loss = 0.0
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for sequences, targets in test_loader:
                sequences, targets = sequences.to(self.device), targets.to(self.device)
                outputs = model(sequences)
                loss = criterion(outputs, targets)
                total_loss += loss.item()
                
                predictions.extend(outputs.cpu().numpy().flatten())
                actuals.extend(targets.cpu().numpy().flatten())
        
        test_loss = total_loss / len(test_loader)
        test_mae = np.mean(np.abs(np.array(predictions) - np.array(actuals)))
        
        # Calculate accuracy (within 2% of actual)
        errors = np.abs(np.array(predictions) - np.array(actuals))
        accuracy = np.mean(errors < 0.02) * 100
        
        return test_loss, test_mae, accuracy
