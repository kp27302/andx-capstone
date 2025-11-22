"""GRU Model for time series forecasting"""
import torch
import torch.nn as nn
from typing import Tuple, Optional
import numpy as np

class GRUModel(nn.Module):
    """GRU neural network for cryptocurrency price prediction"""
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1
    ):
        super(GRUModel, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        
        # GRU layers
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Output layer
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        # x shape: (batch_size, sequence_length, input_size)
        gru_out, _ = self.gru(x)
        # Take last output
        last_output = gru_out[:, -1, :]
        # Apply dropout
        last_output = self.dropout(last_output)
        # Final prediction
        output = self.fc(last_output)
        return output
    
    def predict(self, x: np.ndarray, device: str = 'cpu') -> np.ndarray:
        """Make prediction"""
        self.eval()
        with torch.no_grad():
            x_tensor = torch.FloatTensor(x).to(device)
            if len(x_tensor.shape) == 2:
                x_tensor = x_tensor.unsqueeze(0)  # Add batch dimension
            prediction = self.forward(x_tensor)
            return prediction.cpu().numpy()
