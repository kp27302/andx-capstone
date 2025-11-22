"""Early Stopping utility for preventing overfitting"""
from typing import Optional

class EarlyStopping:
    """Early stopping callback to prevent overfitting"""
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0001,
        mode: str = 'min',
        restore_best_weights: bool = True
    ):
        """
        Initialize early stopping
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as an improvement
            mode: 'min' for loss (lower is better) or 'max' for metrics (higher is better)
            restore_best_weights: Whether to restore best weights when stopping
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best_weights = restore_best_weights
        
        self.counter = 0
        self.best_score = float('inf') if mode == 'min' else float('-inf')
        self.early_stop = False
        self.best_weights = None
    
    def __call__(self, score: float, model_weights=None) -> bool:
        """
        Check if training should stop early
        
        Args:
            score: Current validation score (loss or metric)
            model_weights: Current model state dict (optional)
        
        Returns:
            True if training should stop, False otherwise
        """
        if self.mode == 'min':
            improved = score < (self.best_score - self.min_delta)
        else:  # mode == 'max'
            improved = score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = score
            self.counter = 0
            if model_weights is not None:
                self.best_weights = model_weights.copy() if hasattr(model_weights, 'copy') else model_weights
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop
    
    def get_best_weights(self):
        """Get best model weights"""
        return self.best_weights
    
    def reset(self):
        """Reset early stopping state"""
        self.counter = 0
        self.best_score = float('inf') if self.mode == 'min' else float('-inf')
        self.early_stop = False
        self.best_weights = None

