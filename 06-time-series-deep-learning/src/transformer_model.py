"""
Transformer Model Implementation for Time Series Forecasting
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        """
        Initialize positional encoding
        
        Parameters:
        d_model (int): Dimension of the model
        max_len (int): Maximum sequence length
        """
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
        x (torch.Tensor): Input tensor of shape (seq_len, batch_size, d_model)
        
        Returns:
        torch.Tensor: Output tensor with positional encoding
        """
        x = x + self.pe[:x.size(0), :]
        return x

class TransformerForecasting(nn.Module):
    def __init__(self, input_size, output_size, d_model=512, nhead=8, 
                 num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048,
                 dropout=0.1, max_seq_length=100):
        """
        Initialize Transformer forecasting model
        
        Parameters:
        input_size (int): Size of input features
        output_size (int): Size of output features
        d_model (int): Dimension of the model
        nhead (int): Number of attention heads
        num_encoder_layers (int): Number of encoder layers
        num_decoder_layers (int): Number of decoder layers
        dim_feedforward (int): Dimension of feedforward network
        dropout (float): Dropout rate
        max_seq_length (int): Maximum sequence length
        """
        super(TransformerForecasting, self).__init__()
        
        self.input_size = input_size
        self.output_size = output_size
        self.d_model = d_model
        self.max_seq_length = max_seq_length
        
        # Input embedding
        self.input_embedding = nn.Linear(input_size, d_model)
        
        # Output embedding
        self.output_embedding = nn.Linear(output_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_seq_length)
        self.pos_decoder = PositionalEncoding(d_model, max_seq_length)
        
        # Transformer
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )
        
        # Output projection
        self.output_projection = nn.Linear(d_model, output_size)
        
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights"""
        initrange = 0.1
        self.input_embedding.weight.data.uniform_(-initrange, initrange)
        self.output_embedding.weight.data.uniform_(-initrange, initrange)
        self.output_projection.bias.data.zero_()
        self.output_projection.weight.data.uniform_(-initrange, initrange)
    
    def forward(self, src, tgt):
        """
        Forward pass
        
        Parameters:
        src (torch.Tensor): Source sequence of shape (src_seq_len, batch_size, input_size)
        tgt (torch.Tensor): Target sequence of shape (tgt_seq_len, batch_size, output_size)
        
        Returns:
        torch.Tensor: Output sequence of shape (tgt_seq_len, batch_size, output_size)
        """
        # Embed input
        src_embed = self.input_embedding(src) * math.sqrt(self.d_model)
        tgt_embed = self.output_embedding(tgt) * math.sqrt(self.d_model)
        
        # Add positional encoding
        src_embed = self.pos_encoder(src_embed)
        tgt_embed = self.pos_decoder(tgt_embed)
        
        # Create masks
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(0)).to(src.device)
        
        # Transformer forward pass
        output = self.transformer(src_embed, tgt_embed, tgt_mask=tgt_mask)
        
        # Project to output size
        output = self.output_projection(output)
        
        return output
    
    def generate_square_subsequent_mask(self, sz):
        """
        Generate square subsequent mask for decoder
        
        Parameters:
        sz (int): Size of the mask
        
        Returns:
        torch.Tensor: Subsequent mask
        """
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask
    
    def predict(self, src, max_length=24):
        """
        Generate predictions for future time steps
        
        Parameters:
        src (torch.Tensor): Source sequence
        max_length (int): Maximum prediction length
        
        Returns:
        torch.Tensor: Predictions
        """
        self.eval()
        with torch.no_grad():
            # Start with zeros as initial target
            tgt = torch.zeros(1, src.size(1), self.output_size).to(src.device)
            
            # Generate predictions step by step
            for i in range(max_length):
                # Get prediction
                output = self.forward(src, tgt)
                
                # Append next prediction to target
                next_pred = output[-1:, :, :].unsqueeze(0)
                tgt = torch.cat([tgt, next_pred], dim=0)
        
        return tgt[1:]  # Remove initial zero

class ProbabilisticTransformer(TransformerForecasting):
    def __init__(self, input_size, output_size, d_model=512, nhead=8, 
                 num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048,
                 dropout=0.1, max_seq_length=100):
        """
        Initialize probabilistic Transformer model
        
        Parameters:
        input_size (int): Size of input features
        output_size (int): Size of output features
        d_model (int): Dimension of the model
        nhead (int): Number of attention heads
        num_encoder_layers (int): Number of encoder layers
        num_decoder_layers (int): Number of decoder layers
        dim_feedforward (int): Dimension of feedforward network
        dropout (float): Dropout rate
        max_seq_length (int): Maximum sequence length
        """
        super(ProbabilisticTransformer, self).__init__(
            input_size, output_size, d_model, nhead, num_encoder_layers,
            num_decoder_layers, dim_feedforward, dropout, max_seq_length
        )
        
        # Output projections for mean and standard deviation
        self.mean_projection = nn.Linear(d_model, output_size)
        self.std_projection = nn.Linear(d_model, output_size)
        
        # Remove the original output projection
        del self.output_projection
    
    def forward(self, src, tgt):
        """
        Forward pass with probabilistic output
        
        Parameters:
        src (torch.Tensor): Source sequence
        tgt (torch.Tensor): Target sequence
        
        Returns:
        tuple: (mean, std) predictions
        """
        # Embed input
        src_embed = self.input_embedding(src) * math.sqrt(self.d_model)
        tgt_embed = self.output_embedding(tgt) * math.sqrt(self.d_model)
        
        # Add positional encoding
        src_embed = self.pos_encoder(src_embed)
        tgt_embed = self.pos_decoder(tgt_embed)
        
        # Create masks
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(0)).to(src.device)
        
        # Transformer forward pass
        output = self.transformer(src_embed, tgt_embed, tgt_mask=tgt_mask)
        
        # Project to mean and standard deviation
        mean = self.mean_projection(output)
        std = F.softplus(self.std_projection(output))  # Ensure positive std
        
        return mean, std
    
    def predict(self, src, max_length=24, num_samples=100):
        """
        Generate probabilistic predictions
        
        Parameters:
        src (torch.Tensor): Source sequence
        max_length (int): Maximum prediction length
        num_samples (int): Number of samples for uncertainty quantification
        
        Returns:
        tuple: (mean_predictions, std_predictions, samples)
        """
        self.eval()
        with torch.no_grad():
            # Start with zeros as initial target
            tgt = torch.zeros(1, src.size(1), self.output_size).to(src.device)
            
            # Store predictions
            means = []
            stds = []
            
            # Generate predictions step by step
            for i in range(max_length):
                # Get prediction
                mean, std = self.forward(src, tgt)
                
                # Store current predictions
                means.append(mean[-1:, :, :])
                stds.append(std[-1:, :, :])
                
                # Sample from distribution
                sample = torch.normal(mean[-1:, :, :], std[-1:, :, :])
                
                # Append sample to target
                tgt = torch.cat([tgt, sample], dim=0)
            
            # Stack predictions
            mean_preds = torch.cat(means, dim=0)
            std_preds = torch.cat(stds, dim=0)
            
            # Generate multiple samples for uncertainty quantification
            samples = []
            for _ in range(num_samples):
                tgt_sample = torch.zeros(1, src.size(1), self.output_size).to(src.device)
                sample_preds = []
                
                for i in range(max_length):
                    mean, std = self.forward(src, tgt_sample)
                    sample = torch.normal(mean[-1:, :, :], std[-1:, :, :])
                    sample_preds.append(sample)
                    tgt_sample = torch.cat([tgt_sample, sample], dim=0)
                
                samples.append(torch.cat(sample_preds, dim=0))
            
            samples = torch.stack(samples, dim=0)
        
        return mean_preds, std_preds, samples