"""
LSTM Model Implementation for Time Series Forecasting
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class LSTMForecasting(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, 
                 dropout=0.2, bidirectional=False):
        """
        Initialize LSTM forecasting model
        
        Parameters:
        input_size (int): Size of input features
        hidden_size (int): Size of hidden layers
        num_layers (int): Number of LSTM layers
        output_size (int): Size of output features
        dropout (float): Dropout rate
        bidirectional (bool): Whether to use bidirectional LSTM
        """
        super(LSTMForecasting, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.bidirectional = bidirectional
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Output layer
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.fc = nn.Linear(lstm_output_size, output_size)
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
        x (torch.Tensor): Input tensor of shape (batch_size, seq_len, input_size)
        
        Returns:
        torch.Tensor: Output tensor of shape (batch_size, seq_len, output_size)
        """
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)
        
        # Apply dropout
        lstm_out = self.dropout(lstm_out)
        
        # Output layer
        output = self.fc(lstm_out)
        
        return output
    
    def predict(self, x, future_steps=1):
        """
        Predict future values
        
        Parameters:
        x (torch.Tensor): Input tensor
        future_steps (int): Number of future steps to predict
        
        Returns:
        torch.Tensor: Predictions
        """
        self.eval()
        with torch.no_grad():
            predictions = []
            current_input = x
            
            for _ in range(future_steps):
                # Get prediction
                output = self.forward(current_input)
                
                # Extract last prediction
                last_pred = output[:, -1:, :]  # (batch_size, 1, output_size)
                
                # Append to predictions
                predictions.append(last_pred)
                
                # Update input for next prediction
                current_input = torch.cat([current_input[:, 1:, :], last_pred], dim=1)
            
            # Concatenate predictions
            predictions = torch.cat(predictions, dim=1)
        
        return predictions

class AttentionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, 
                 dropout=0.2, bidirectional=False):
        """
        Initialize LSTM with attention mechanism
        
        Parameters:
        input_size (int): Size of input features
        hidden_size (int): Size of hidden layers
        num_layers (int): Number of LSTM layers
        output_size (int): Size of output features
        dropout (float): Dropout rate
        bidirectional (bool): Whether to use bidirectional LSTM
        """
        super(AttentionLSTM, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.bidirectional = bidirectional
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Attention mechanism
        attention_input_size = hidden_size * 2 if bidirectional else hidden_size
        self.attention = nn.Linear(attention_input_size, 1)
        
        # Output layer
        self.fc = nn.Linear(attention_input_size, output_size)
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Forward pass with attention
        
        Parameters:
        x (torch.Tensor): Input tensor of shape (batch_size, seq_len, input_size)
        
        Returns:
        torch.Tensor: Output tensor of shape (batch_size, output_size)
        """
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)  # (batch_size, seq_len, hidden_size*2)
        
        # Apply attention
        attention_weights = self.attention(lstm_out)  # (batch_size, seq_len, 1)
        attention_weights = torch.softmax(attention_weights, dim=1)  # (batch_size, seq_len, 1)
        
        # Apply attention weights
        context = torch.sum(lstm_out * attention_weights, dim=1)  # (batch_size, hidden_size*2)
        
        # Apply dropout
        context = self.dropout(context)
        
        # Output layer
        output = self.fc(context)  # (batch_size, output_size)
        
        return output, attention_weights

class MultiHorizonLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, 
                 horizon=24, dropout=0.2):
        """
        Initialize multi-horizon LSTM model
        
        Parameters:
        input_size (int): Size of input features
        hidden_size (int): Size of hidden layers
        num_layers (int): Number of LSTM layers
        output_size (int): Size of output features
        horizon (int): Forecasting horizon
        dropout (float): Dropout rate
        """
        super(MultiHorizonLSTM, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.horizon = horizon
        
        # Encoder LSTM
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Decoder LSTM
        self.decoder = nn.LSTM(
            input_size=output_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Output layers for each time step
        self.output_layers = nn.ModuleList([
            nn.Linear(hidden_size, output_size) for _ in range(horizon)
        ])
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, target=None):
        """
        Forward pass for multi-horizon forecasting
        
        Parameters:
        x (torch.Tensor): Input tensor of shape (batch_size, seq_len, input_size)
        target (torch.Tensor): Target tensor for teacher forcing (optional)
        
        Returns:
        torch.Tensor: Output tensor of shape (batch_size, horizon, output_size)
        """
        batch_size = x.size(0)
        
        # Encoder forward pass
        encoder_out, (hidden, cell) = self.encoder(x)
        
        # Initialize decoder input (zeros)
        decoder_input = torch.zeros(batch_size, 1, self.output_size).to(x.device)
        
        # Store predictions
        predictions = []
        
        # Decoder forward pass
        decoder_hidden = hidden
        decoder_cell = cell
        
        for t in range(self.horizon):
            # Decoder step
            decoder_out, (decoder_hidden, decoder_cell) = self.decoder(
                decoder_input, (decoder_hidden, decoder_cell)
            )
            
            # Apply dropout
            decoder_out = self.dropout(decoder_out)
            
            # Output projection
            output = self.output_layers[t](decoder_out.squeeze(1))
            predictions.append(output)
            
            # Prepare next decoder input
            if target is not None and torch.rand(1).item() < 0.5:  # Teacher forcing
                decoder_input = target[:, t:t+1, :]
            else:
                decoder_input = output.unsqueeze(1)
        
        # Stack predictions
        predictions = torch.stack(predictions, dim=1)
        
        return predictions

class ProbabilisticLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, 
                 dropout=0.2):
        """
        Initialize probabilistic LSTM model
        
        Parameters:
        input_size (int): Size of input features
        hidden_size (int): Size of hidden layers
        num_layers (int): Number of LSTM layers
        output_size (int): Size of output features
        dropout (float): Dropout rate
        """
        super(ProbabilisticLSTM, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Output layers for mean and standard deviation
        self.mean_layer = nn.Linear(hidden_size, output_size)
        self.std_layer = nn.Linear(hidden_size, output_size)
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Forward pass with probabilistic output
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        tuple: (mean, std) predictions
        """
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)
        
        # Apply dropout to last output
        last_output = self.dropout(lstm_out[:, -1, :])
        
        # Compute mean and standard deviation
        mean = self.mean_layer(last_output)
        std = F.softplus(self.std_layer(last_output))  # Ensure positive std
        
        return mean, std
    
    def predict(self, x, num_samples=100):
        """
        Generate probabilistic predictions
        
        Parameters:
        x (torch.Tensor): Input tensor
        num_samples (int): Number of samples for uncertainty quantification
        
        Returns:
        tuple: (mean, std, samples) predictions
        """
        self.eval()
        with torch.no_grad():
            mean, std = self.forward(x)
            
            # Generate samples
            samples = torch.normal(mean.unsqueeze(0).repeat(num_samples, 1, 1), 
                                 std.unsqueeze(0).repeat(num_samples, 1, 1))
        
        return mean, std, samples
    
    def loss_function(self, mean, std, target):
        """
        Compute negative log-likelihood loss
        
        Parameters:
        mean (torch.Tensor): Predicted mean
        std (torch.Tensor): Predicted standard deviation
        target (torch.Tensor): Target values
        
        Returns:
        torch.Tensor: Loss value
        """
        # Compute negative log-likelihood
        loss = torch.log(std) + 0.5 * ((target - mean) / std) ** 2
        return torch.mean(loss)