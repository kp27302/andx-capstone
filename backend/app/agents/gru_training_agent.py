"""GRU Training Agent - Trains GRU model on market and on-chain data"""
from crewai import Agent
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import Dict, Tuple
from datetime import datetime
import os
from app.config.agent_config import llm
from app.config.data_config import DataConfig
from app.config.skills_config import get_skills_config
from app.models.gru_model import GRUModel
from app.utils.monitoring import monitor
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

class GRUTrainingAgent:
    """GRU model training agent with scientific skills integration"""
    
    def __init__(self):
        self.agent = Agent(
            role='GRU Model Trainer',
            goal='Train, validate, and optimize GRU models for price prediction',
            backstory="""You are an expert deep learning engineer specializing in time series forecasting.
            You prepare data, train GRU models, validate performance, and ensure models generalize well
            to unseen data. You use date-based splits to prevent data leakage. You leverage scientific
            skills for advanced data preprocessing and model optimization.""",
            llm=llm,
            verbose=True,
            allow_delegation=False
        )
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sequence_length = 60
        self.skills_config = get_skills_config()
    
    @monitor.track_performance('gru_training')
    def train_model(
        self,
        market_token,
        onchain_token,
        symbol: str = "BTC"
    ) -> GRUTrainingAgentToken:
        """Train GRU model on market and on-chain data"""
        print(f"🧠 Training GRU model for {symbol}...")
        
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
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        # Create data loaders
        train_dataset = TimeSeriesDataset(X_train, y_train)
        val_dataset = TimeSeriesDataset(X_val, y_val)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        
        # Training loop
        best_val_loss = float('inf')
        best_model_state = None
        training_history = []
        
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
            
            scheduler.step(val_loss)
            training_history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss})
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        # Load best model
        model.load_state_dict(best_model_state)
        
        # Test evaluation
        test_loss, test_mae, test_accuracy = self._evaluate_model(model, X_test, y_test)
        
        # Save model
        model_dir = f"./data/models/gru"
        os.makedirs(model_dir, exist_ok=True)
        model_path = f"{model_dir}/gru_best_model_{symbol}_{input_size}.pth"
        torch.save({
            'model_state_dict': model.state_dict(),
            'input_size': input_size,
            'hidden_size': 128,
            'num_layers': 2,
            'scalers': scalers
        }, model_path)
        
        # Create token
        token = GRUTrainingAgentToken(
            symbol=symbol,
            model_path=model_path,
            training_metrics={
                'final_train_loss': training_history[-1]['train_loss'],
                'best_val_loss': best_val_loss,
                'epochs_trained': epochs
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
    
    def _prepare_data(
        self,
        market_token,
        onchain_token
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Prepare data with date-based splits"""
        # Combine market and on-chain data
        market_df = market_token.data.copy()
        onchain_df = onchain_token.data.copy()
        
        # Merge on index (timestamp)
        combined_df = market_df.join(onchain_df, how='inner', rsuffix='_onchain')
        
        # Add indicators
        for indicator_name, indicator_series in market_token.indicators.items():
            combined_df[f'indicator_{indicator_name}'] = indicator_series
        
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
        
        # Prepare features (exclude sentiment)
        feature_cols = [col for col in combined_df.columns if 'sentiment' not in col.lower()]
        target_col = 'close'
        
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
