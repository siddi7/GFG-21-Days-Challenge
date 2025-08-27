"""
Training Utilities for Mini-GPT
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional
import math
import time
from tqdm import tqdm

class TextDataset(Dataset):
    def __init__(self, texts: List[str], tokenizer, max_length: int = 512, 
                 stride: int = 256):
        """
        Initialize text dataset
        
        Parameters:
        texts (list): List of texts
        tokenizer: Tokenizer instance
        max_length (int): Maximum sequence length
        stride (int): Stride for sliding window
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        
        # Tokenize all texts
        self.examples = []
        for text in texts:
            # Encode text
            tokens = self.tokenizer.encode(text)
            
            # Create sliding windows
            for i in range(0, len(tokens) - max_length + 1, stride):
                self.examples.append(tokens[i:i + max_length])
    
    def __len__(self):
        """Get dataset length"""
        return len(self.examples)
    
    def __getitem__(self, idx):
        """Get item by index"""
        tokens = self.examples[idx]
        
        # Create input and target
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)  # All but last token
        target_ids = torch.tensor(tokens[1:], dtype=torch.long)   # All but first token
        
        return input_ids, target_ids

class TrainingLogger:
    def __init__(self, log_file: str = None):
        """
        Initialize training logger
        
        Parameters:
        log_file (str): Path to log file (optional)
        """
        self.log_file = log_file
        self.logs = []
    
    def log(self, message: str):
        """
        Log message
        
        Parameters:
        message (str): Message to log
        """
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        log_message = f"[{timestamp}] {message}"
        
        # Print to console
        print(log_message)
        
        # Save to logs
        self.logs.append(log_message)
        
        # Write to file if specified
        if self.log_file:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(log_message + '\n')
    
    def save_logs(self, path: str):
        """
        Save logs to file
        
        Parameters:
        path (str): Path to save logs
        """
        with open(path, 'w', encoding='utf-8') as f:
            for log in self.logs:
                f.write(log + '\n')

class LearningRateScheduler:
    def __init__(self, optimizer, d_model: int, warmup_steps: int = 4000):
        """
        Initialize learning rate scheduler with warmup
        
        Parameters:
        optimizer: Optimizer
        d_model (int): Model dimension
        warmup_steps (int): Number of warmup steps
        """
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0
    
    def step(self):
        """Update learning rate"""
        self.step_num += 1
        
        # Calculate learning rate with warmup
        lr = self.d_model ** (-0.5) * min(
            self.step_num ** (-0.5),
            self.step_num * self.warmup_steps ** (-1.5)
        )
        
        # Update optimizer learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
    def get_lr(self):
        """Get current learning rate"""
        if self.step_num == 0:
            return 0
        return self.d_model ** (-0.5) * min(
            self.step_num ** (-0.5),
            self.step_num * self.warmup_steps ** (-1.5)
        )

class ModelTrainer:
    def __init__(self, model, tokenizer, device: torch.device = None):
        """
        Initialize model trainer
        
        Parameters:
        model: Model to train
        tokenizer: Tokenizer
        device (torch.device): Device to train on
        """
        self.model = model
        self.tokenizer = tokenizer
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        self.model.to(self.device)
        self.logger = TrainingLogger()
    
    def train(self, train_texts: List[str], val_texts: List[str] = None,
              epochs: int = 10, batch_size: int = 32, learning_rate: float = 1e-4,
              max_length: int = 512, save_path: str = 'models/mini_gpt.pth'):
        """
        Train the model
        
        Parameters:
        train_texts (list): Training texts
        val_texts (list): Validation texts (optional)
        epochs (int): Number of epochs
        batch_size (int): Batch size
        learning_rate (float): Learning rate
        max_length (int): Maximum sequence length
        save_path (str): Path to save model
        """
        # Create datasets
        self.logger.log("Creating datasets...")
        train_dataset = TextDataset(train_texts, self.tokenizer, max_length)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        if val_texts:
            val_dataset = TextDataset(val_texts, self.tokenizer, max_length)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        else:
            val_loader = None
        
        # Define loss function and optimizer
        criterion = nn.CrossEntropyLoss(ignore_index=self.tokenizer.special_tokens.get('<PAD>', 0))
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, betas=(0.9, 0.98), eps=1e-9)
        scheduler = LearningRateScheduler(optimizer, self.model.d_model)
        
        # Training loop
        self.logger.log("Starting training...")
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            total_train_loss = 0
            train_batches = 0
            
            progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
            for batch_input, batch_target in progress_bar:
                batch_input, batch_target = batch_input.to(self.device), batch_target.to(self.device)
                
                # Forward pass
                optimizer.zero_grad()
                logits = self.model(batch_input)
                
                # Reshape for loss calculation
                logits = logits.view(-1, logits.size(-1))
                targets = batch_target.view(-1)
                
                # Calculate loss
                loss = criterion(logits, targets)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                # Update parameters
                optimizer.step()
                scheduler.step()
                
                # Update progress
                total_train_loss += loss.item()
                train_batches += 1
                progress_bar.set_postfix({'loss': loss.item(), 'lr': scheduler.get_lr()})
            
            # Calculate average training loss
            avg_train_loss = total_train_loss / train_batches
            
            # Validation phase
            avg_val_loss = 0
            if val_loader:
                self.model.eval()
                total_val_loss = 0
                val_batches = 0
                
                with torch.no_grad():
                    for batch_input, batch_target in val_loader:
                        batch_input, batch_target = batch_input.to(self.device), batch_target.to(self.device)
                        
                        # Forward pass
                        logits = self.model(batch_input)
                        
                        # Reshape for loss calculation
                        logits = logits.view(-1, logits.size(-1))
                        targets = batch_target.view(-1)
                        
                        # Calculate loss
                        loss = criterion(logits, targets)
                        
                        total_val_loss += loss.item()
                        val_batches += 1
                
                avg_val_loss = total_val_loss / val_batches
            
            # Log epoch results
            log_message = f"Epoch {epoch+1}/{epochs} - "
            log_message += f"Train Loss: {avg_train_loss:.4f} - "
            if val_loader:
                log_message += f"Val Loss: {avg_val_loss:.4f} - "
            log_message += f"LR: {scheduler.get_lr():.6f}"
            self.logger.log(log_message)
            
            # Save best model
            if val_loader and avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(self.model.state_dict(), save_path)
                self.logger.log(f"Best model saved to {save_path}")
        
        # Save final model
        final_path = save_path.replace('.pth', '_final.pth')
        torch.save(self.model.state_dict(), final_path)
        self.logger.log(f"Final model saved to {final_path}")
    
    def evaluate_perplexity(self, texts: List[str], batch_size: int = 32, 
                           max_length: int = 512) -> float:
        """
        Evaluate model perplexity
        
        Parameters:
        texts (list): Texts to evaluate
        batch_size (int): Batch size
        max_length (int): Maximum sequence length
        
        Returns:
        float: Perplexity score
        """
        self.logger.log("Evaluating perplexity...")
        
        # Create dataset
        dataset = TextDataset(texts, self.tokenizer, max_length)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        # Define loss function
        criterion = nn.CrossEntropyLoss(ignore_index=self.tokenizer.special_tokens.get('<PAD>', 0))
        
        # Evaluation
        self.model.eval()
        total_loss = 0
        total_tokens = 0
        
        with torch.no_grad():
            for batch_input, batch_target in tqdm(dataloader, desc="Evaluating"):
                batch_input, batch_target = batch_input.to(self.device), batch_target.to(self.device)
                
                # Forward pass
                logits = self.model(batch_input)
                
                # Reshape for loss calculation
                logits = logits.view(-1, logits.size(-1))
                targets = batch_target.view(-1)
                
                # Calculate loss
                loss = criterion(logits, targets)
                
                # Count non-pad tokens
                non_pad_tokens = (targets != self.tokenizer.special_tokens.get('<PAD>', 0)).sum().item()
                
                total_loss += loss.item() * non_pad_tokens
                total_tokens += non_pad_tokens
        
        # Calculate perplexity
        avg_loss = total_loss / total_tokens
        perplexity = math.exp(avg_loss)
        
        self.logger.log(f"Perplexity: {perplexity:.2f}")
        return perplexity

class GradientCheckpointer:
    def __init__(self, model):
        """
        Initialize gradient checkpointer
        
        Parameters:
        model: Model to checkpoint
        """
        self.model = model
        self.checkpoint_gradients = {}
    
    def save_gradients(self, name: str):
        """
        Save current gradients
        
        Parameters:
        name (str): Checkpoint name
        """
        gradients = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                gradients[name] = param.grad.clone()
        self.checkpoint_gradients[name] = gradients
    
    def load_gradients(self, name: str):
        """
        Load saved gradients
        
        Parameters:
        name (str): Checkpoint name
        """
        if name in self.checkpoint_gradients:
            for name, param in self.model.named_parameters():
                if name in self.checkpoint_gradients[name] and param.grad is not None:
                    param.grad.copy_(self.checkpoint_gradients[name][name])

def create_attention_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Create causal attention mask
    
    Parameters:
    seq_len (int): Sequence length
    device (torch.device): Device
    
    Returns:
    torch.Tensor: Attention mask
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)