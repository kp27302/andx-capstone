"""K-Fold Cross-Validation for Time Series with Rolling Window Stability"""
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sklearn.model_selection import TimeSeriesSplit
from datetime import datetime, timedelta
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from app.models.gru_model import GRUModel
from app.config.data_config import DataConfig

class TimeSeriesKFold:
    """K-Fold Cross-Validation for Time Series with Rolling Window"""
    
    def __init__(self, n_splits: int = 5, test_size: Optional[int] = None):
        """
        Initialize K-Fold validator for time series
        
        Args:
            n_splits: Number of folds
            test_size: Size of test set for each fold (if None, uses default)
        """
        self.n_splits = n_splits
        self.test_size = test_size
        self.tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    
    def split(self, data: pd.DataFrame) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/test splits for time series
        
        Returns:
            List of (train_indices, test_indices) tuples
        """
        indices = np.arange(len(data))
        splits = []
        for train_idx, test_idx in self.tscv.split(indices):
            splits.append((train_idx, test_idx))
        return splits
    
    def get_fold_distributions(
        self,
        data: pd.DataFrame,
        target_col: str = 'close'
    ) -> Dict:
        """
        Get distribution statistics for each fold
        
        Returns:
            Dictionary with fold distributions
        """
        splits = self.split(data)
        distributions = {}
        
        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            train_data = data.iloc[train_idx]
            test_data = data.iloc[test_idx]
            
            distributions[f'fold_{fold_idx + 1}'] = {
                'train': {
                    'size': len(train_idx),
                    'date_range': (train_data.index[0], train_data.index[-1]),
                    'target_mean': float(train_data[target_col].mean()),
                    'target_std': float(train_data[target_col].std()),
                    'target_min': float(train_data[target_col].min()),
                    'target_max': float(train_data[target_col].max())
                },
                'test': {
                    'size': len(test_idx),
                    'date_range': (test_data.index[0], test_data.index[-1]),
                    'target_mean': float(test_data[target_col].mean()),
                    'target_std': float(test_data[target_col].std()),
                    'target_min': float(test_data[target_col].min()),
                    'target_max': float(test_data[target_col].max())
                }
            }
        
        return distributions

class RollingWindowValidator:
    """Rolling Window Validation for Time Series Stability"""
    
    def __init__(
        self,
        window_size: int = 60,
        step_size: int = 30,
        min_train_size: int = 100
    ):
        """
        Initialize rolling window validator
        
        Args:
            window_size: Size of rolling window
            step_size: Step size for rolling window
            min_train_size: Minimum training set size
        """
        self.window_size = window_size
        self.step_size = step_size
        self.min_train_size = min_train_size
    
    def generate_windows(
        self,
        data: pd.DataFrame
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Generate rolling window train/test splits
        
        Returns:
            List of (train_data, test_data) tuples
        """
        windows = []
        total_size = len(data)
        
        for start_idx in range(0, total_size - self.window_size, self.step_size):
            train_end = start_idx + self.window_size - self.step_size
            test_start = train_end
            test_end = start_idx + self.window_size
            
            if train_end < self.min_train_size:
                continue
            
            train_data = data.iloc[:train_end]
            test_data = data.iloc[test_start:test_end]
            
            windows.append((train_data, test_data))
        
        return windows
    
    def evaluate_stability(
        self,
        model: nn.Module,
        windows: List[Tuple[pd.DataFrame, pd.DataFrame]],
        feature_cols: List[str],
        target_col: str = 'close',
        scaler_X=None,
        scaler_y=None,
        device: str = 'cpu'
    ) -> Dict:
        """
        Evaluate model stability across rolling windows
        
        Returns:
            Dictionary with stability metrics
        """
        results = []
        
        for window_idx, (train_data, test_data) in enumerate(windows):
            # Prepare test data
            X_test = scaler_X.transform(test_data[feature_cols].values)
            y_test = scaler_y.transform(test_data[[target_col]].values).flatten()
            
            # Create sequences
            sequences = []
            targets = []
            seq_len = 60
            
            for i in range(len(X_test) - seq_len):
                sequences.append(X_test[i:i+seq_len])
                targets.append(y_test[i+seq_len])
            
            if len(sequences) == 0:
                continue
            
            sequences = np.array(sequences)
            targets = np.array(targets)
            
            # Evaluate
            model.eval()
            predictions = []
            with torch.no_grad():
                for seq in sequences:
                    seq_tensor = torch.FloatTensor(seq).unsqueeze(0).to(device)
                    pred = model(seq_tensor).cpu().numpy()[0, 0]
                    predictions.append(pred)
            
            predictions = np.array(predictions)
            
            # Calculate metrics
            mse = np.mean((predictions - targets) ** 2)
            mae = np.mean(np.abs(predictions - targets))
            mape = np.mean(np.abs((predictions - targets) / (targets + 1e-8))) * 100
            
            results.append({
                'window': window_idx + 1,
                'mse': float(mse),
                'mae': float(mae),
                'mape': float(mape),
                'test_size': len(test_data),
                'date_range': (test_data.index[0].isoformat(), test_data.index[-1].isoformat())
            })
        
        if not results:
            return {'stability_score': 0.0, 'windows': []}
        
        # Calculate stability metrics
        mse_values = [r['mse'] for r in results]
        mae_values = [r['mae'] for r in results]
        
        stability_score = 1.0 / (1.0 + np.std(mse_values) / (np.mean(mse_values) + 1e-8))
        
        return {
            'stability_score': float(stability_score),
            'mean_mse': float(np.mean(mse_values)),
            'std_mse': float(np.std(mse_values)),
            'mean_mae': float(np.mean(mae_values)),
            'std_mae': float(np.std(mae_values)),
            'windows': results,
            'num_windows': len(results)
        }

