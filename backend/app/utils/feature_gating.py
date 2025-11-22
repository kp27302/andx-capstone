"""Feature Gating and Importance Tracking for GRU Models"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error
import json
from pathlib import Path

class FeatureGating:
    """Feature gating and importance tracking"""
    
    def __init__(self, model: nn.Module, feature_names: List[str]):
        """
        Initialize feature gating
        
        Args:
            model: Trained GRU model
            feature_names: List of feature names
        """
        self.model = model
        self.feature_names = feature_names
        self.importance_scores = {}
        self.gating_threshold = 0.01  # Minimum importance to keep feature
    
    def calculate_permutation_importance(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_repeats: int = 10,
        random_state: int = 42,
        device: str = 'cpu'
    ) -> Dict[str, float]:
        """
        Calculate permutation importance for features
        
        Args:
            X: Input sequences (n_samples, seq_len, n_features)
            y: Target values
            n_repeats: Number of permutation repeats
            random_state: Random seed
            device: Device for model inference
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        self.model.eval()
        baseline_predictions = []
        
        # Get baseline predictions
        with torch.no_grad():
            for seq in X:
                seq_tensor = torch.FloatTensor(seq).unsqueeze(0).to(device)
                pred = self.model(seq_tensor).cpu().numpy()[0, 0]
                baseline_predictions.append(pred)
        
        baseline_predictions = np.array(baseline_predictions)
        baseline_mse = mean_squared_error(y, baseline_predictions)
        
        importance_scores = {}
        
        # Calculate importance for each feature
        for feature_idx, feature_name in enumerate(self.feature_names):
            permuted_mse_scores = []
            
            for _ in range(n_repeats):
                # Permute feature
                X_permuted = X.copy()
                np.random.seed(random_state + _)
                perm_indices = np.random.permutation(len(X_permuted))
                X_permuted[:, :, feature_idx] = X_permuted[perm_indices, :, feature_idx]
                
                # Get predictions with permuted feature
                predictions = []
                with torch.no_grad():
                    for seq in X_permuted:
                        seq_tensor = torch.FloatTensor(seq).unsqueeze(0).to(device)
                        pred = self.model(seq_tensor).cpu().numpy()[0, 0]
                        predictions.append(pred)
                
                predictions = np.array(predictions)
                permuted_mse = mean_squared_error(y, predictions)
                permuted_mse_scores.append(permuted_mse)
            
            # Importance = increase in MSE when feature is permuted
            importance = np.mean(permuted_mse_scores) - baseline_mse
            importance_scores[feature_name] = float(importance)
        
        self.importance_scores = importance_scores
        return importance_scores
    
    def calculate_gradient_importance(
        self,
        X: np.ndarray,
        y: np.ndarray,
        device: str = 'cpu'
    ) -> Dict[str, float]:
        """
        Calculate feature importance using gradients
        
        Args:
            X: Input sequences
            y: Target values
            device: Device for computation
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        self.model.train()
        criterion = nn.MSELoss()
        
        X_tensor = torch.FloatTensor(X).to(device)
        y_tensor = torch.FloatTensor(y).to(device)
        
        X_tensor.requires_grad = True
        
        # Forward pass
        outputs = self.model(X_tensor)
        loss = criterion(outputs.squeeze(), y_tensor)
        
        # Backward pass
        self.model.zero_grad()
        loss.backward()
        
        # Calculate importance as mean absolute gradient
        importance_scores = {}
        gradients = X_tensor.grad.abs().mean(dim=(0, 1)).cpu().numpy()
        
        for feature_idx, feature_name in enumerate(self.feature_names):
            if feature_idx < len(gradients):
                importance_scores[feature_name] = float(gradients[feature_idx])
        
        self.importance_scores = importance_scores
        return importance_scores
    
    def gate_features(
        self,
        threshold: Optional[float] = None
    ) -> Tuple[List[str], List[str]]:
        """
        Gate features based on importance scores
        
        Args:
            threshold: Importance threshold (if None, uses default)
        
        Returns:
            Tuple of (kept_features, gated_features)
        """
        if threshold is None:
            threshold = self.gating_threshold
        
        if not self.importance_scores:
            return self.feature_names, []
        
        # Normalize importance scores
        max_importance = max(self.importance_scores.values()) if self.importance_scores.values() else 1.0
        normalized_scores = {
            name: score / max_importance if max_importance > 0 else 0
            for name, score in self.importance_scores.items()
        }
        
        kept_features = [
            name for name, score in normalized_scores.items()
            if score >= threshold
        ]
        
        gated_features = [
            name for name in self.feature_names
            if name not in kept_features
        ]
        
        return kept_features, gated_features
    
    def get_feature_importance_report(self) -> Dict:
        """
        Get comprehensive feature importance report
        
        Returns:
            Dictionary with importance metrics
        """
        if not self.importance_scores:
            return {
                'features': self.feature_names,
                'importance_scores': {},
                'top_features': [],
                'gated_features': []
            }
        
        # Sort by importance
        sorted_features = sorted(
            self.importance_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        kept_features, gated_features = self.gate_features()
        
        return {
            'features': self.feature_names,
            'importance_scores': self.importance_scores,
            'sorted_features': sorted_features,
            'top_features': [name for name, _ in sorted_features[:10]],
            'kept_features': kept_features,
            'gated_features': gated_features,
            'num_kept': len(kept_features),
            'num_gated': len(gated_features)
        }
    
    def save_importance_report(self, filepath: Path):
        """Save feature importance report to JSON"""
        report = self.get_feature_importance_report()
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)

