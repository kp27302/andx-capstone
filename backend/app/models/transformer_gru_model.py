"""Transformer + GRU Hybrid Model for Cryptocurrency Price Prediction

Designed specifically for the non-stationary and volatile nature of crypto markets.
This architecture combines the strengths of two paradigms:
1. **Transformers**: Capture global, long-range dependencies and structural patterns (cycles, support/resistance).
2. **GRUs (Gated Recurrent Units)**: efficient at modeling short-term temporal dependencies and volatility clustering (momentum).

Key Crypto-Specific Features:
- **Feature Fusion**: Dynamically weights heterogeneous inputs (On-chain vs. Market vs. Sentiment).
- **Causal Masking**: Strictly prevents look-ahead bias, critical for valid backtesting.
- **Cross-Attention**: Allows the decoder to focus on specific historical "events" (shocks/regime changes) relevant to the current prediction.
- **Unbounded Output**: Regression output suitable for high-variance price assets (no sigmoid saturation).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


class PositionalEncoding(nn.Module):
    """
    Injects information about the relative or absolute position of tokens in the sequence.
    
    For Crypto Data:
    - **Learnable PE**: Recommended for financial time-series. Unlike NLP (fixed relative positions), 
      market phases (bull/bear) may distort time perception. Learnable embeddings adapt to 
      irregular volatility cycles better than fixed sinusoidal functions.
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1, learnable: bool = False):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.learnable = learnable
        
        if learnable:
            # Learnable positional encoding for crypto volatility
            self.pe = nn.Parameter(torch.randn(max_len, 1, d_model))
        else:
            # Standard sinusoidal PE
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            pe = pe.unsqueeze(1)  # (max_len, 1, d_model)
            self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        if self.learnable:
            x = x + self.pe[:x.size(0), :, :]
        else:
            x = x + self.pe[:x.size(0), :, :]
        return self.dropout(x)


class CrossAttention(nn.Module):
    """
    Cross-Attention Mechanism: The Bridge between Past Context and Future Prediction.
    
    Purpose in Crypto:
    Allows the GRU Decoder (predicting the next price) to dynamically attend to relevant 
    periods in the Transformer Encoder's history. For example, if the current setup resembles 
    a historical 'pump', this layer helps the model focus on that specific past event to 
    inform the next step.
    """
    def __init__(self, hidden_size: int, d_model: int, nhead: int = 8, dropout: float = 0.1):
        super(CrossAttention, self).__init__()
        self.hidden_size = hidden_size
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        
        # Query from GRU hidden state (hidden_size -> d_model), Key/Value from encoder output
        self.q_proj = nn.Linear(hidden_size, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, gru_hidden: torch.Tensor, encoder_out: torch.Tensor) -> torch.Tensor:
        """
        Args:
            gru_hidden: (batch, hidden_size) - current GRU decoder hidden state
            encoder_out: (seq_len, batch, d_model) - Transformer encoder output
        Returns:
            context: (batch, d_model) - attention-weighted encoder context
        """
        batch_size = gru_hidden.size(0)
        seq_len = encoder_out.size(0)
        
        # Project GRU hidden state to d_model for query
        gru_hidden_proj = self.q_proj(gru_hidden)  # (batch, d_model)
        gru_hidden_expanded = gru_hidden_proj.unsqueeze(0)  # (1, batch, d_model)
        
        # Project encoder output to key and value
        K = self.k_proj(encoder_out)  # (seq_len, batch, d_model)
        V = self.v_proj(encoder_out)  # (seq_len, batch, d_model)
        
        # Reshape for multi-head attention
        # Q: (1, batch, d_model) -> (1, batch, nhead, head_dim) -> (1, nhead, batch, head_dim)
        Q = gru_hidden_expanded.view(1, batch_size, self.nhead, self.head_dim).transpose(1, 2)  # (1, nhead, batch, head_dim)
        # K, V: (seq_len, batch, d_model) -> (seq_len, batch, nhead, head_dim) -> (seq_len, nhead, batch, head_dim)
        K = K.view(seq_len, batch_size, self.nhead, self.head_dim).transpose(1, 2)  # (seq_len, nhead, batch, head_dim)
        V = V.view(seq_len, batch_size, self.nhead, self.head_dim).transpose(1, 2)  # (seq_len, nhead, batch, head_dim)
        
        # Scaled dot-product attention
        # Q: (1, nhead, batch, head_dim), K: (seq_len, nhead, batch, head_dim)
        # We need to compute Q @ K^T for each head and batch
        # Use einsum: 'nhbd,shbd->nhbs' where n=1, h=nhead, b=batch, s=seq_len, d=head_dim
        scores = torch.einsum('nhbd,shbd->nhbs', Q, K) / math.sqrt(self.head_dim)  # (1, nhead, batch, seq_len)
        attn_weights = F.softmax(scores, dim=-1)  # (1, nhead, batch, seq_len)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        # attn_weights: (1, nhead, batch, seq_len)
        # V: (seq_len, nhead, batch, head_dim)
        # We want: sum over seq_len of attn_weights[0, h, b, s] * V[s, h, b, d] -> (1, nhead, batch, head_dim)
        
        # Apply attention to values using batched matrix multiplication
        # attn_weights: (1, nhead, batch, seq_len)
        # V: (seq_len, nhead, batch, head_dim)
        
        # Debug: check actual shapes
        if attn_weights.shape != (1, self.nhead, batch_size, seq_len):
            raise RuntimeError(f"attn_weights shape mismatch: got {attn_weights.shape}, expected (1, {self.nhead}, {batch_size}, {seq_len})")
        
        # Remove leading dimension from attn_weights
        attn_squeezed = attn_weights[0]  # (nhead, batch, seq_len)
        
        # Verify shape before reshaping
        expected_attn_shape = (self.nhead, batch_size, seq_len)
        if attn_squeezed.shape != expected_attn_shape:
            raise RuntimeError(f"attn_squeezed shape mismatch: got {attn_squeezed.shape}, expected {expected_attn_shape}. attn_weights was {attn_weights.shape}")
        
        # Reshape for batched matmul: (nhead, batch, seq_len) -> (nhead * batch, 1, seq_len)
        attn_reshaped = attn_squeezed.contiguous().view(self.nhead * batch_size, 1, seq_len)  # (nhead*batch, 1, seq_len)
        
        # Reshape V: (seq_len, nhead, batch, head_dim) -> (nhead * batch, seq_len, head_dim)
        V_permuted = V.permute(1, 2, 0, 3).contiguous()  # (nhead, batch, seq_len, head_dim)
        V_reshaped = V_permuted.view(self.nhead * batch_size, seq_len, self.head_dim)  # (nhead*batch, seq_len, head_dim)
        
        # Batched matmul: (nhead*batch, 1, seq_len) @ (nhead*batch, seq_len, head_dim) -> (nhead*batch, 1, head_dim)
        context = torch.bmm(attn_reshaped, V_reshaped)  # (nhead*batch, 1, head_dim)
        
        # Reshape back: (nhead*batch, 1, head_dim) -> (nhead, batch, head_dim)
        context = context.squeeze(1).view(self.nhead, batch_size, self.head_dim)  # (nhead, batch, head_dim)
        
        # Add back the leading dimension: (nhead, batch, head_dim) -> (1, nhead, batch, head_dim)
        context = context.unsqueeze(0)  # (1, nhead, batch, head_dim)
        
        # Reshape: (1, nhead, batch, head_dim) -> (1, batch, nhead, head_dim) -> (1, batch, d_model)
        # Permute to swap nhead and batch: (1, nhead, batch, head_dim) -> (1, batch, nhead, head_dim)
        context = context.permute(0, 2, 1, 3)  # (1, batch, nhead, head_dim)
        # Flatten nhead and head_dim: (1, batch, nhead, head_dim) -> (1, batch, nhead * head_dim)
        context = context.contiguous().view(1, batch_size, self.nhead * self.head_dim)  # (1, batch, d_model)
        
        # Verify d_model matches
        if context.size(-1) != self.d_model:
            raise RuntimeError(f"Dimension mismatch: got {context.size(-1)}, expected d_model={self.d_model} (nhead={self.nhead}, head_dim={self.head_dim})")
        
        context = self.out_proj(context)  # (1, batch, d_model)
        
        # Residual connection and layer norm (with projected GRU hidden state)
        context = self.layer_norm(context + gru_hidden_expanded)
        
        return context.squeeze(0)  # (batch, d_model)


class FeatureFusion(nn.Module):
    """
    Attention-based Feature Fusion for Heterogeneous Data Sources.
    
    Crypto markets are driven by diverse signals:
    - **Continuous**: Price, Moving Averages (Smooth)
    - **Bursty**: Volume, Interactions (Spikes)
    - **Bounded**: RSI, Fear & Greed Index (0-100)
    - **On-Chain**: Hashrate, Active Addresses (Trend-based)
    
    This layer allows the model to learn which feature sets are dominant for the current regime 
    (e.g., ignoring 'Sentiment' during a purely technical breakout).
    """
    def __init__(self, input_size: int, d_model: int, dropout: float = 0.1):
        super(FeatureFusion, self).__init__()
        self.input_size = input_size
        self.d_model = d_model
        
        # Feature-specific projections
        self.feature_proj = nn.Linear(input_size, d_model)
        self.feature_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,
            dropout=dropout,
            batch_first=False
        )
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (seq_len, batch, input_size)
        Returns:
            fused: (seq_len, batch, d_model)
        """
        # Project features
        x_proj = self.feature_proj(x)  # (seq_len, batch, d_model)
        
        # Self-attention over features to learn feature importance
        x_attn, _ = self.feature_attention(x_proj, x_proj, x_proj)
        
        # Residual connection and layer norm
        fused = self.layer_norm(x_proj + self.dropout(x_attn))
        
        return fused


class TransformerGRUHybrid(nn.Module):
    """
    Hybrid Encoder-Decoder Architecture for Cryptocurrency Time-Series Forecasting.
    
    Structure:
    1. **Feature Fusion**: Self-attention over input features to weigh signal importance.
    2. **Transformer Encoder**: Processes the entire lookback window globally. Captures 
       "Regimes" (e.g., ranging vs trending) via self-attention mechanisms.
    3. **GRU Decoder**: Generates the prediction autoregressively. Being a RNN, it is 
       naturally suited for maintaining a "hidden state" of momentary market momentum.
    4. **Cross-Attention**: Connects the Decoder's momentum state with the Encoder's 
       global regime map.
       
    This hybrid approach aims to mitigate the "lag" often seen in pure LSTM/GRU models 
    while preserving the local sequence coherence often lost in pure Transformers.
    """
    
    def __init__(
        self,
        input_size: int,
        d_model: int = 128,
        nhead: int = 8,
        num_transformer_layers: int = 2,
        hidden_size: int = 128,
        num_gru_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1,
        sequence_length: int = 60,
        use_feature_fusion: bool = True,
        learnable_pe: bool = False
    ):
        super(TransformerGRUHybrid, self).__init__()
        
        self.input_size = input_size
        self.d_model = d_model
        self.hidden_size = hidden_size
        self.sequence_length = sequence_length
        self.output_size = output_size
        
        # Feature fusion layer (optional, for heterogeneous feature weighting)
        self.use_feature_fusion = use_feature_fusion
        if use_feature_fusion:
            self.feature_fusion = FeatureFusion(input_size, d_model, dropout)
        else:
            # Simple projection
            self.input_projection = nn.Linear(input_size, d_model)
            self.input_norm = nn.LayerNorm(d_model)
        
        # Positional encoding (can be learnable for crypto)
        self.pos_encoder = PositionalEncoding(
            d_model, 
            max_len=sequence_length, 
            dropout=dropout,
            learnable=learnable_pe
        )
        
        # Transformer encoder layers with proper normalization
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=False,  # (seq_len, batch, features)
            activation='gelu',
            norm_first=True  # Pre-norm architecture (LayerNorm before attention)
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
        
        # GRU decoder: processes Transformer encoder output
        # Input is d_model (from encoder) + d_model (from cross-attention context)
        self.gru = nn.GRU(
            input_size=d_model,  # Will be concatenated with attention context
            hidden_size=hidden_size,
            num_layers=num_gru_layers,
            dropout=dropout if num_gru_layers > 1 else 0,
            batch_first=False  # (seq_len, batch, features)
        )
        
        # Cross-attention: GRU decoder attends to encoder output
        self.cross_attention = CrossAttention(hidden_size, d_model, nhead, dropout)
        
        # Context fusion: Combine GRU output with attention context
        self.context_fusion = nn.Linear(d_model + hidden_size, hidden_size)
        self.context_norm = nn.LayerNorm(hidden_size)
        
        # Output layer: Unbounded regression (no sigmoid)
        # Predicts price change or residual (unbounded)
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)
        
        # Temporal normalization (optional)
        self.temporal_norm = nn.LayerNorm(hidden_size)
    
    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Generate causal mask to prevent future information leakage"""
        # Generate upper triangular mask (True = masked, False = allowed)
        # PyTorch expects mask where True positions are masked out
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        return mask
    
    def forward(
        self, 
        x: torch.Tensor, 
        return_all_steps: bool = False
    ) -> torch.Tensor:
        """
        Forward pass with encoder-decoder architecture
        
        Args:
            x: Tensor of shape (batch_size, sequence_length, input_size)
            return_all_steps: If True, return predictions for all timesteps (for multi-step)
        Returns:
            output: Tensor of shape (batch_size, output_size) or (batch_size, seq_len, output_size)
        """
        batch_size, seq_len, input_size = x.shape
        
        # Transpose for Transformer: (seq_len, batch, input_size)
        x = x.transpose(0, 1)
        
        # Feature fusion or simple projection
        if self.use_feature_fusion:
            x = self.feature_fusion(x)  # (seq_len, batch, d_model)
        else:
            x = self.input_projection(x)  # (seq_len, batch, d_model)
            x = self.input_norm(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)  # (seq_len, batch, d_model)
        
        # Transformer encoder with causal masking
        # Output: H^(L) = {H^(L)_{t-T-1}, ..., H^(L)_{t-1}}
        # Generate causal mask to prevent future information leakage
        causal_mask = self._generate_causal_mask(seq_len, x.device)
        # Pass mask as second positional argument
        encoder_out = self.transformer_encoder(x, causal_mask)  # (seq_len, batch, d_model)
        
        # GRU decoder with cross-attention
        # Initialize GRU hidden state
        h_0 = torch.zeros(
            self.gru.num_layers, 
            batch_size, 
            self.hidden_size, 
            device=x.device
        )
        
        if return_all_steps:
            # Multi-step prediction: process each timestep
            outputs = []
            h_t = h_0
            
            for t in range(seq_len):
                # Current encoder output at timestep t
                encoder_t = encoder_out[t:t+1, :, :]  # (1, batch, d_model)
                
                # Use last GRU hidden state for cross-attention
                h_last = h_t[-1, :, :]  # (batch, hidden_size)
                
                # Cross-attention: attend to all encoder outputs
                context = self.cross_attention(h_last, encoder_out)  # (batch, d_model)
                
                # Concatenate context with encoder output
                gru_input = encoder_t + context.unsqueeze(0)  # (1, batch, d_model)
                
                # GRU forward
                gru_out, h_t = self.gru(gru_input, h_t)  # gru_out: (1, batch, hidden_size)
                
                # Fuse GRU output with attention context
                fused = torch.cat([gru_out.squeeze(0), context], dim=-1)  # (batch, hidden_size + d_model)
                fused = self.context_fusion(fused)  # (batch, hidden_size)
                fused = self.context_norm(fused)
                fused = self.temporal_norm(fused)
                
                # Output prediction
                output_t = self.output_layer(self.dropout(fused))  # (batch, output_size)
                outputs.append(output_t)
            
            # Stack all timestep predictions
            return torch.stack(outputs, dim=1)  # (batch, seq_len, output_size)
        else:
            # Single-step prediction: use final timestep
            # Process sequence through GRU with cross-attention
            gru_outputs = []
            h_t = h_0
            
            for t in range(seq_len):
                encoder_t = encoder_out[t:t+1, :, :]  # (1, batch, d_model)
                h_last = h_t[-1, :, :]  # (batch, hidden_size)
                
                # Cross-attention
                context = self.cross_attention(h_last, encoder_out)  # (batch, d_model)
                
                # GRU input: encoder output + attention context
                gru_input = encoder_t + context.unsqueeze(0)  # (1, batch, d_model)
                gru_out, h_t = self.gru(gru_input, h_t)
                gru_outputs.append(gru_out)
            
            # Use final GRU hidden state
            final_hidden = h_t[-1, :, :]  # (batch, hidden_size)
            
            # Final cross-attention context
            final_context = self.cross_attention(final_hidden, encoder_out)  # (batch, d_model)
            
            # Fuse hidden state with context
            fused = torch.cat([final_hidden, final_context], dim=-1)  # (batch, hidden_size + d_model)
            fused = self.context_fusion(fused)  # (batch, hidden_size)
            fused = self.context_norm(fused)
            fused = self.temporal_norm(fused)
            
            # Final output: unbounded regression (no sigmoid)
            output = self.output_layer(self.dropout(fused))  # (batch, output_size)
            
            return output
    
    def predict_multi_step(
        self, 
        x: np.ndarray, 
        horizon: int = 1,
        device: str = 'cpu'
    ) -> np.ndarray:
        """
        Multi-step prediction via Autoregressive Decoding.
        
        WARNING: Error accumulation is significant in crypto markets due to high variance.
        Predicting t+5 based on predicted t+1...t+4 can lead to divergence.
        
        Args:
            x: Input sequence (batch_size, sequence_length, input_size) or (sequence_length, input_size)
            horizon: Number of steps ahead to predict
            device: Device to run on
        Returns:
            predictions: (batch_size, horizon, output_size) or (horizon, output_size)
        """
        self.eval()
        with torch.no_grad():
            x_tensor = torch.FloatTensor(x).to(device)
            if len(x_tensor.shape) == 2:
                x_tensor = x_tensor.unsqueeze(0)  # Add batch dimension
            
            batch_size = x_tensor.size(0)
            predictions = []
            
            # Get initial prediction
            current_input = x_tensor
            for step in range(horizon):
                pred = self.forward(current_input)  # (batch, output_size)
                predictions.append(pred)
                
                # For autoregressive: append prediction to input sequence
                # Shift sequence and add prediction as new timestep
                if step < horizon - 1:
                    # Create new input with prediction appended
                    # This requires knowing which features to update (typically price)
                    # For simplicity, we'll use the last timestep's features with updated price
                    last_timestep = current_input[:, -1:, :].clone()  # (batch, 1, input_size)
                    # Update first feature (price) with prediction
                    last_timestep[:, 0, 0] = pred.squeeze(-1)  # Assuming first feature is price
                    current_input = torch.cat([current_input[:, 1:, :], last_timestep], dim=1)
            
            predictions = torch.stack(predictions, dim=1)  # (batch, horizon, output_size)
            return predictions.cpu().numpy()
    
    def predict(self, x: np.ndarray, device: str = 'cpu') -> np.ndarray:
        """Make single-step prediction"""
        self.eval()
        with torch.no_grad():
            x_tensor = torch.FloatTensor(x).to(device)
            if len(x_tensor.shape) == 2:
                x_tensor = x_tensor.unsqueeze(0)  # Add batch dimension
            prediction = self.forward(x_tensor)
            return prediction.cpu().numpy()
