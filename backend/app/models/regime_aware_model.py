"""Regime-Aware Transformer-GRU Hybrid with Attention on Volatility and Trend Signals

This architecture explicitly handles regime changes through:
1. Separate attention mechanisms for volatility and trend signals
2. Regime-conditioned feature processing
3. Multi-horizon prediction capability
4. Directional loss awareness
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


class RegimeAttention(nn.Module):
    """Attention mechanism focused on regime-specific features (volatility/trend)"""
    def __init__(self, d_model: int, num_regime_features: int, nhead: int = 4, dropout: float = 0.1):
        super(RegimeAttention, self).__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.num_regime_features = num_regime_features
        
        # Separate attention for volatility and trend signals
        self.vol_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=False
        )
        self.trend_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=False
        )
        
        # Regime feature projection
        self.regime_proj = nn.Linear(num_regime_features, d_model)
        
        # Fusion layer
        self.fusion = nn.Linear(d_model * 2, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, regime_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (seq_len, batch, d_model) - main sequence features
            regime_features: (seq_len, batch, num_regime_features) - volatility/trend signals
        Returns:
            regime_aware: (seq_len, batch, d_model) - regime-conditioned features
        """
        # Project regime features
        regime_proj = self.regime_proj(regime_features)  # (seq_len, batch, d_model)
        
        # Volatility-focused attention (query from main, key/value from regime)
        vol_context, _ = self.vol_attention(x, regime_proj, regime_proj)
        
        # Trend-focused attention
        trend_context, _ = self.trend_attention(x, regime_proj, regime_proj)
        
        # Combine contexts
        combined = torch.cat([vol_context, trend_context], dim=-1)  # (seq_len, batch, 2*d_model)
        fused = self.fusion(combined)  # (seq_len, batch, d_model)
        
        # Residual connection and normalization
        output = self.layer_norm(x + self.dropout(fused))
        
        return output


class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer"""
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(0), :, :]
        return self.dropout(x)


class RegimeAwareTransformerGRU(nn.Module):
    """
    Regime-aware hybrid model for cryptocurrency prediction
    
    Key features:
    1. Separates base features (price/volume) from regime indicators (volatility/trend)
    2. Uses regime-specific attention mechanisms
    3. GRU decoder with cross-attention to encoder
    4. Multi-horizon prediction capability
    
    Expected feature order:
    - Base features (close, volume, fear_greed_value)
    - Regime features (volatility, trend, liquidity indicators)
    - On-chain features
    """
    
    def __init__(
        self,
        input_size: int,
        num_regime_features: int,  # Number of regime-specific features
        d_model: int = 128,
        nhead: int = 8,
        num_transformer_layers: int = 2,
        hidden_size: int = 128,
        num_gru_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1,
        sequence_length: int = 60
    ):
        super(RegimeAwareTransformerGRU, self).__init__()
        
        self.input_size = input_size
        self.num_regime_features = num_regime_features
        self.d_model = d_model
        self.hidden_size = hidden_size
        self.sequence_length = sequence_length
        self.output_size = output_size
        
        # Input projection
        self.input_projection = nn.Linear(input_size, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len=sequence_length, dropout=dropout)
        
        # Regime-aware attention layer
        self.regime_attention = RegimeAttention(
            d_model=d_model,
            num_regime_features=num_regime_features,
            nhead=4,
            dropout=dropout
        )
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=False,
            activation='gelu',
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
        
        # GRU decoder
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_gru_layers,
            dropout=dropout if num_gru_layers > 1 else 0,
            batch_first=False
        )
        
        # Projection from d_model to hidden_size for cross-attention compatibility
        self.encoder_to_hidden_proj = nn.Linear(d_model, hidden_size)
        
        # Cross-attention between GRU and encoder
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=4,
            dropout=dropout,
            batch_first=False
        )
        
        # Output layers for multi-horizon prediction
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )
        
        # Regime classifier (auxiliary task)
        self.regime_classifier = nn.Linear(hidden_size, 2)  # High/Low volatility
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Generate causal mask to prevent future information leakage"""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        return mask
    
    def extract_regime_features(self, x: torch.Tensor, regime_indices: list) -> torch.Tensor:
        """Extract regime-specific features from input"""
        # x: (seq_len, batch, input_size)
        # Extract features at specified indices
        regime_feats = x[:, :, regime_indices]  # (seq_len, batch, num_regime_features)
        return regime_feats
    
    def forward(
        self,
        x: torch.Tensor,
        regime_feature_indices: list = None,
        return_all_steps: bool = False,
        return_regime_logits: bool = False
    ) -> torch.Tensor:
        """
        Forward pass with regime-aware processing
        
        Args:
            x: (batch_size, sequence_length, input_size)
            regime_feature_indices: List of indices for regime features
            return_all_steps: If True, return predictions for all timesteps
            return_regime_logits: If True, return regime classification logits
        Returns:
            output: (batch_size, output_size) or (batch_size, seq_len, output_size)
            regime_logits (optional): (batch_size, 2) - high/low vol classification
        """
        batch_size, seq_len, input_size = x.shape
        
        # Transpose for Transformer: (seq_len, batch, input_size)
        x = x.transpose(0, 1)
        
        # Extract regime features if indices provided
        if regime_feature_indices is not None:
            regime_features = self.extract_regime_features(x, regime_feature_indices)
        else:
            # Use all features as regime features (fallback)
            regime_features = x
        
        # Project input
        x_proj = self.input_projection(x)  # (seq_len, batch, d_model)
        x_proj = self.input_norm(x_proj)
        
        # Add positional encoding
        x_proj = self.pos_encoder(x_proj)
        
        # Apply regime-aware attention
        x_regime = self.regime_attention(x_proj, regime_features)
        
        # Transformer encoder with causal masking
        causal_mask = self._generate_causal_mask(seq_len, x.device)
        encoder_out = self.transformer_encoder(x_regime, causal_mask)
        
        # GRU decoder
        gru_out, h_n = self.gru(encoder_out)  # gru_out: (seq_len, batch, hidden_size)
        
        # Cross-attention: GRU attends to encoder
        # Use GRU output as query, encoder output as key/value
        # Project encoder_out to hidden_size for compatibility
        encoder_for_attn = self.encoder_to_hidden_proj(encoder_out)  # (seq_len, batch, hidden_size)
        
        attn_out, _ = self.cross_attention(
            query=gru_out,
            key=encoder_for_attn,
            value=encoder_for_attn
        )
        
        # Residual connection
        fused = self.layer_norm(gru_out + self.dropout(attn_out))
        
        if return_all_steps:
            # Multi-horizon prediction
            # fused: (seq_len, batch, hidden_size)
            fused_transposed = fused.transpose(0, 1)  # (batch, seq_len, hidden_size)
            outputs = self.output_layer(fused_transposed)  # (batch, seq_len, output_size)
            
            if return_regime_logits:
                # Use final hidden state for regime classification
                final_hidden = h_n[-1]  # (batch, hidden_size)
                regime_logits = self.regime_classifier(final_hidden)
                return outputs, regime_logits
            return outputs
        else:
            # Single-step prediction: use final timestep
            final_hidden = fused[-1]  # (batch, hidden_size)
            output = self.output_layer(final_hidden)  # (batch, output_size)
            
            if return_regime_logits:
                regime_logits = self.regime_classifier(final_hidden)
                return output, regime_logits
            return output
    
    def predict_multi_horizon(
        self,
        x: np.ndarray,
        horizon: int = 3,
        device: str = 'cpu'
    ) -> np.ndarray:
        """Multi-horizon prediction"""
        self.eval()
        with torch.no_grad():
            x_tensor = torch.FloatTensor(x).to(device)
            if len(x_tensor.shape) == 2:
                x_tensor = x_tensor.unsqueeze(0)
            
            # Get predictions for multiple horizons
            predictions = self.forward(x_tensor, return_all_steps=True)
            
            # Return last 'horizon' predictions
            return predictions[:, -horizon:, :].cpu().numpy()


class DirectionalLoss(nn.Module):
    """
    Custom loss combining regression loss with directional accuracy
    
    Penalizes:
    1. MSE for magnitude
    2. Getting the direction (sign) wrong
    
    Supports:
    - Hinge loss: margin-based directional penalty
    - BCE sign loss: binary cross-entropy on sign prediction
    """
    def __init__(self, alpha: float = 0.3, beta: float = 0.2, loss_type: str = 'hinge+bce'):
        """
        Args:
            alpha: Weight for hinge directional loss (0 to 1)
            beta: Weight for BCE sign loss (0 to 1)
            loss_type: 'hinge', 'bce', or 'hinge+bce'
        """
        super(DirectionalLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.loss_type = loss_type
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()
        
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor, prev_values: torch.Tensor = None):
        """
        Args:
            predictions: (batch, horizon) or (batch, 1) - predicted prices
            targets: (batch, horizon) or (batch, 1) - actual prices
            prev_values: (batch, horizon) or (batch, 1) - previous prices for direction calculation
        Returns:
            combined_loss: scalar
        """
        # Regression loss
        mse_loss = self.mse(predictions, targets)
        
        if prev_values is None:
            return mse_loss
        
        # Calculate directions (handles both single and multi-horizon)
        pred_direction = predictions - prev_values  # (batch, horizon)
        true_direction = targets - prev_values  # (batch, horizon)
        
        total_loss = mse_loss
        
        # Hinge directional loss
        if 'hinge' in self.loss_type and self.alpha > 0:
            # Hinge loss: penalize if sign(pred) != sign(true)
            # margin-based: max(0, -pred_dir * true_dir)
            hinge_loss = torch.relu(-pred_direction * true_direction).mean()
            total_loss = total_loss * (1 - self.alpha) + self.alpha * hinge_loss
        
        # BCE on sign(y[t+1] - y[t])
        if 'bce' in self.loss_type and self.beta > 0:
            # Convert signs to binary labels: up=1, down=0
            # sign returns -1, 0, 1, so we need to map to {0, 1}
            true_sign_binary = (true_direction > 0).float()  # 1 if up, 0 if down/flat
            
            # Use raw direction magnitude as logits for BCE
            # Normalize by std to get reasonable logit scale
            pred_logits = pred_direction / (pred_direction.std() + 1e-8)
            
            bce_loss = self.bce(pred_logits, true_sign_binary)
            
            # Combine with existing loss
            if 'hinge' in self.loss_type:
                # Already combined MSE with hinge, now add BCE
                total_loss = total_loss * (1 - self.beta) + self.beta * bce_loss
            else:
                # Only MSE so far, combine with BCE
                total_loss = total_loss * (1 - self.beta) + self.beta * bce_loss
        
        return total_loss


class MultiHorizonDirectionalLoss(nn.Module):
    """
    Multi-horizon loss that learns shape, not just point predictions
    
    Combines:
    1. MSE across all horizons
    2. Directional consistency across horizons
    3. Shape similarity (correlation between predicted and actual sequences)
    """
    def __init__(self, alpha: float = 0.3, beta: float = 0.2, gamma: float = 0.1):
        """
        Args:
            alpha: Weight for directional loss
            beta: Weight for BCE sign loss
            gamma: Weight for shape similarity loss
        """
        super(MultiHorizonDirectionalLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()
        
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor, prev_values: torch.Tensor = None):
        """
        Args:
            predictions: (batch, horizon) - predicted prices for multiple steps
            targets: (batch, horizon) - actual prices for multiple steps
            prev_values: (batch, 1) - starting price (for first step direction)
        Returns:
            combined_loss: scalar
        """
        # 1. MSE across all horizons
        mse_loss = self.mse(predictions, targets)
        
        # 2. Directional loss (step-to-step changes within horizon)
        if predictions.size(1) > 1:
            # Compare direction of changes within the sequence
            pred_changes = predictions[:, 1:] - predictions[:, :-1]  # (batch, horizon-1)
            true_changes = targets[:, 1:] - targets[:, :-1]  # (batch, horizon-1)
            
            # Hinge loss on directions
            hinge_loss = torch.relu(-pred_changes * true_changes).mean()
            
            # BCE on signs
            true_sign_binary = (true_changes > 0).float()
            pred_logits = pred_changes / (pred_changes.std() + 1e-8)
            bce_loss = self.bce(pred_logits, true_sign_binary)
        else:
            # Single horizon - use prev_values
            if prev_values is not None:
                pred_changes = predictions - prev_values
                true_changes = targets - prev_values
                hinge_loss = torch.relu(-pred_changes * true_changes).mean()
                true_sign_binary = (true_changes > 0).float()
                pred_logits = pred_changes / (pred_changes.std() + 1e-8)
                bce_loss = self.bce(pred_logits, true_sign_binary)
            else:
                hinge_loss = torch.tensor(0.0, device=predictions.device)
                bce_loss = torch.tensor(0.0, device=predictions.device)
        
        # 3. Shape similarity (correlation loss)
        if predictions.size(1) > 1:
            # Compute correlation between predicted and actual sequences
            pred_centered = predictions - predictions.mean(dim=1, keepdim=True)
            target_centered = targets - targets.mean(dim=1, keepdim=True)
            
            # Cosine similarity (correlation proxy)
            pred_norm = torch.norm(pred_centered, dim=1, keepdim=True) + 1e-8
            target_norm = torch.norm(target_centered, dim=1, keepdim=True) + 1e-8
            
            correlation = (pred_centered * target_centered).sum(dim=1, keepdim=True) / (pred_norm * target_norm)
            shape_loss = (1 - correlation).mean()  # Minimize dissimilarity
        else:
            shape_loss = torch.tensor(0.0, device=predictions.device)
        
        # Combine all losses
        total_loss = (
            (1 - self.alpha - self.beta - self.gamma) * mse_loss +
            self.alpha * hinge_loss +
            self.beta * bce_loss +
            self.gamma * shape_loss
        )
        
        return total_loss

