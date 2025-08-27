"""
Mini-GPT Implementation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Optional, Tuple

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        """
        Initialize multi-head attention
        
        Parameters:
        d_model (int): Model dimension
        num_heads (int): Number of attention heads
        dropout (float): Dropout rate
        """
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Linear projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        # Scaling factor
        self.scale = torch.sqrt(torch.FloatTensor([self.d_k]))
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Parameters:
        query (torch.Tensor): Query tensor
        key (torch.Tensor): Key tensor
        value (torch.Tensor): Value tensor
        mask (torch.Tensor): Attention mask
        
        Returns:
        tuple: (output, attention_weights)
        """
        batch_size = query.size(0)
        
        # Linear projections
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)
        
        # Split into heads
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale.to(Q.device)
        
        # Apply mask
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Softmax attention weights
        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        
        # Apply attention to values
        x = torch.matmul(attention, V)
        
        # Concatenate heads
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # Output projection
        x = self.W_o(x)
        
        return x, attention

class PositionwiseFeedforward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        """
        Initialize position-wise feedforward network
        
        Parameters:
        d_model (int): Model dimension
        d_ff (int): Feedforward dimension
        dropout (float): Dropout rate
        """
        super(PositionwiseFeedforward, self).__init__()
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        torch.Tensor: Output tensor
        """
        x = self.relu(self.linear1(x))
        x = self.dropout(x)
        x = self.linear2(x)
        return x

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        """
        Initialize positional encoding
        
        Parameters:
        d_model (int): Model dimension
        max_len (int): Maximum sequence length
        """
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        torch.Tensor: Output tensor with positional encoding
        """
        return x + self.pe[:, :x.size(1)]

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        """
        Initialize transformer block
        
        Parameters:
        d_model (int): Model dimension
        num_heads (int): Number of attention heads
        d_ff (int): Feedforward dimension
        dropout (float): Dropout rate
        """
        super(TransformerBlock, self).__init__()
        
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = PositionwiseFeedforward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass
        
        Parameters:
        x (torch.Tensor): Input tensor
        mask (torch.Tensor): Attention mask
        
        Returns:
        torch.Tensor: Output tensor
        """
        # Multi-head attention
        attn_output, _ = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Position-wise feedforward
        ff_output = self.ff(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 512, num_heads: int = 8,
                 num_layers: int = 6, d_ff: int = 2048, max_len: int = 1024,
                 dropout: float = 0.1):
        """
        Initialize Mini-GPT model
        
        Parameters:
        vocab_size (int): Vocabulary size
        d_model (int): Model dimension
        num_heads (int): Number of attention heads
        num_layers (int): Number of transformer layers
        d_ff (int): Feedforward dimension
        max_len (int): Maximum sequence length
        dropout (float): Dropout rate
        """
        super(MiniGPT, self).__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, max_len)
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Output layer
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights"""
        initrange = 0.1
        self.token_embedding.weight.data.uniform_(-initrange, initrange)
        self.output_projection.bias.data.zero_()
        self.output_projection.weight.data.uniform_(-initrange, initrange)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass
        
        Parameters:
        x (torch.Tensor): Input tensor of token indices
        mask (torch.Tensor): Attention mask
        
        Returns:
        torch.Tensor: Output logits
        """
        # Token embedding
        x = self.token_embedding(x) * math.sqrt(self.d_model)
        
        # Positional encoding
        x = self.positional_encoding(x)
        
        # Dropout
        x = self.dropout(x)
        
        # Transformer blocks
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x, mask)
        
        # Output projection
        logits = self.output_projection(x)
        
        return logits
    
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, 
                 temperature: float = 1.0, do_sample: bool = True) -> torch.Tensor:
        """
        Generate text
        
        Parameters:
        input_ids (torch.Tensor): Input token indices
        max_new_tokens (int): Maximum number of new tokens to generate
        temperature (float): Sampling temperature
        do_sample (bool): Whether to sample or use greedy decoding
        
        Returns:
        torch.Tensor: Generated token indices
        """
        self.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Forward pass
                logits = self.forward(input_ids)
                
                # Get logits for the last token
                logits = logits[:, -1, :] / temperature
                
                # Sample or greedy
                if do_sample:
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                
                # Append to input
                input_ids = torch.cat([input_ids, next_token], dim=1)
        
        return input_ids

class CausalAttentionMask:
    @staticmethod
    def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Create causal attention mask
        
        Parameters:
        seq_len (int): Sequence length
        device (torch.device): Device to create mask on
        
        Returns:
        torch.Tensor: Causal mask
        """
        mask = torch.tril(torch.ones(seq_len, seq_len)).to(device)
        return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)

class ModelWithSafety(nn.Module):
    def __init__(self, base_model: MiniGPT, safety_classifier: Optional[nn.Module] = None):
        """
        Initialize model with safety measures
        
        Parameters:
        base_model (MiniGPT): Base GPT model
        safety_classifier (nn.Module): Safety classifier (optional)
        """
        super(ModelWithSafety, self).__init__()
        self.base_model = base_model
        self.safety_classifier = safety_classifier
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass
        
        Parameters:
        x (torch.Tensor): Input tensor
        mask (torch.Tensor): Attention mask
        
        Returns:
        torch.Tensor: Output logits
        """
        return self.base_model(x, mask)
    
    def generate_safely(self, input_ids: torch.Tensor, max_new_tokens: int,
                       temperature: float = 1.0, do_sample: bool = True,
                       safety_threshold: float = 0.8) -> Tuple[torch.Tensor, bool]:
        """
        Generate text with safety measures
        
        Parameters:
        input_ids (torch.Tensor): Input token indices
        max_new_tokens (int): Maximum number of new tokens to generate
        temperature (float): Sampling temperature
        do_sample (bool): Whether to sample or use greedy decoding
        safety_threshold (float): Safety threshold for content filtering
        
        Returns:
        tuple: (generated_tokens, is_safe)
        """
        # Generate text
        generated_ids = self.base_model.generate(
            input_ids, max_new_tokens, temperature, do_sample
        )
        
        # Check safety if classifier is available
        is_safe = True
        if self.safety_classifier is not None:
            self.safety_classifier.eval()
            with torch.no_grad():
                safety_logits = self.safety_classifier(generated_ids)
                safety_probs = F.softmax(safety_logits, dim=-1)
                unsafe_prob = safety_probs[:, 1].max().item()  # Assuming class 1 is unsafe
                is_safe = unsafe_prob < safety_threshold
        
        return generated_ids, is_safe

class SafetyClassifier(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, num_classes: int = 2):
        """
        Initialize safety classifier
        
        Parameters:
        vocab_size (int): Vocabulary size
        d_model (int): Model dimension
        num_classes (int): Number of classes (safe/unsafe)
        """
        super(SafetyClassifier, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(d_model * 2, num_classes)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Parameters:
        x (torch.Tensor): Input token indices
        
        Returns:
        torch.Tensor: Classification logits
        """
        # Embedding
        embedded = self.embedding(x)
        
        # LSTM
        lstm_out, _ = self.lstm(embedded)
        
        # Global max pooling
        pooled = torch.max(lstm_out, dim=1)[0]
        
        # Classification
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        
        return logits