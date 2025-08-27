"""
Model Ensemble Module for Time Series Forecasting
"""
import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Union

class TimeSeriesEnsemble:
    def __init__(self, models: List[nn.Module], weights: List[float] = None):
        """
        Initialize time series ensemble
        
        Parameters:
        models (List[nn.Module]): List of models to ensemble
        weights (List[float]): List of weights for each model (default: equal weights)
        """
        self.models = models
        self.num_models = len(models)
        
        if weights is None:
            # Equal weights
            self.weights = [1.0 / self.num_models] * self.num_models
        else:
            if len(weights) != self.num_models:
                raise ValueError("Number of weights must match number of models")
            # Normalize weights
            total_weight = sum(weights)
            self.weights = [w / total_weight for w in weights]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through ensemble
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        torch.Tensor: Ensemble output
        """
        # Get predictions from all models
        predictions = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                pred = model(x)
                predictions.append(pred)
        
        # Weighted average
        ensemble_pred = torch.zeros_like(predictions[0])
        for i, (pred, weight) in enumerate(zip(predictions, self.weights)):
            ensemble_pred += weight * pred
        
        return ensemble_pred
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Make predictions using ensemble
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        torch.Tensor: Ensemble predictions
        """
        return self.forward(x)
    
    def predict_with_uncertainty(self, x: torch.Tensor, 
                               num_samples: int = 100) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions with uncertainty quantification
        
        Parameters:
        x (torch.Tensor): Input tensor
        num_samples (int): Number of samples for uncertainty estimation
        
        Returns:
        tuple: (mean_predictions, std_predictions)
        """
        # Collect predictions from all models
        all_predictions = []
        
        for model in self.models:
            model.eval()
            model_predictions = []
            
            with torch.no_grad():
                for _ in range(num_samples):
                    pred = model(x)
                    model_predictions.append(pred)
            
            # Stack predictions for this model
            model_predictions = torch.stack(model_predictions, dim=0)
            all_predictions.append(model_predictions)
        
        # Combine predictions from all models
        # Shape: (num_models, num_samples, batch_size, seq_len, output_size)
        all_predictions = torch.stack(all_predictions, dim=0)
        
        # Weighted average across models
        weighted_predictions = torch.zeros_like(all_predictions[0])
        for i, weight in enumerate(self.weights):
            weighted_predictions += weight * all_predictions[i]
        
        # Compute mean and standard deviation
        mean_predictions = torch.mean(weighted_predictions, dim=0)
        std_predictions = torch.std(weighted_predictions, dim=0)
        
        return mean_predictions, std_predictions

class StackingEnsemble:
    def __init__(self, base_models: List[nn.Module], meta_model: nn.Module):
        """
        Initialize stacking ensemble
        
        Parameters:
        base_models (List[nn.Module]): List of base models
        meta_model (nn.Module): Meta model for combining predictions
        """
        self.base_models = base_models
        self.meta_model = meta_model
    
    def fit_meta_model(self, X_train: torch.Tensor, y_train: torch.Tensor,
                      X_val: torch.Tensor = None, y_val: torch.Tensor = None,
                      epochs: int = 100, lr: float = 0.001):
        """
        Train the meta model using base model predictions
        
        Parameters:
        X_train (torch.Tensor): Training input data
        y_train (torch.Tensor): Training target data
        X_val (torch.Tensor): Validation input data (optional)
        y_val (torch.Tensor): Validation target data (optional)
        epochs (int): Number of training epochs
        lr (float): Learning rate
        """
        # Get base model predictions
        base_predictions_train = self._get_base_predictions(X_train)
        base_predictions_val = self._get_base_predictions(X_val) if X_val is not None else None
        
        # Train meta model
        optimizer = torch.optim.Adam(self.meta_model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        for epoch in range(epochs):
            self.meta_model.train()
            optimizer.zero_grad()
            
            # Forward pass
            meta_pred = self.meta_model(base_predictions_train)
            loss = criterion(meta_pred, y_train)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Validation
            if X_val is not None and epoch % 10 == 0:
                self.meta_model.eval()
                with torch.no_grad():
                    meta_pred_val = self.meta_model(base_predictions_val)
                    val_loss = criterion(meta_pred_val, y_val)
                    print(f'Epoch {epoch}, Train Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}')
    
    def _get_base_predictions(self, X: torch.Tensor) -> torch.Tensor:
        """
        Get predictions from all base models
        
        Parameters:
        X (torch.Tensor): Input data
        
        Returns:
        torch.Tensor: Concatenated base model predictions
        """
        predictions = []
        
        for model in self.base_models:
            model.eval()
            with torch.no_grad():
                pred = model(X)
                predictions.append(pred)
        
        # Concatenate predictions
        return torch.cat(predictions, dim=-1)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Make predictions using stacking ensemble
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        torch.Tensor: Stacked ensemble predictions
        """
        # Get base model predictions
        base_predictions = self._get_base_predictions(x)
        
        # Meta model prediction
        self.meta_model.eval()
        with torch.no_grad():
            final_prediction = self.meta_model(base_predictions)
        
        return final_prediction

class BayesianEnsemble:
    def __init__(self, models: List[nn.Module]):
        """
        Initialize Bayesian ensemble
        
        Parameters:
        models (List[nn.Module]): List of models to ensemble
        """
        self.models = models
        self.num_models = len(models)
    
    def predict_with_bayesian_uncertainty(self, x: torch.Tensor, 
                                        num_samples: int = 100) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions with Bayesian uncertainty quantification
        
        Parameters:
        x (torch.Tensor): Input tensor
        num_samples (int): Number of samples for uncertainty estimation
        
        Returns:
        tuple: (mean_predictions, std_predictions)
        """
        # Collect predictions from all models
        all_predictions = []
        
        for model in self.models:
            model.eval()
            model_predictions = []
            
            with torch.no_grad():
                for _ in range(num_samples):
                    pred = model(x)
                    model_predictions.append(pred)
            
            # Stack predictions for this model
            model_predictions = torch.stack(model_predictions, dim=0)
            all_predictions.append(model_predictions)
        
        # Combine predictions from all models
        # Shape: (num_models, num_samples, batch_size, seq_len, output_size)
        all_predictions = torch.stack(all_predictions, dim=0)
        
        # Bayesian averaging (equal weights)
        mean_predictions = torch.mean(all_predictions, dim=0)
        std_predictions = torch.std(all_predictions, dim=0)
        
        # Final predictions (mean of means and sqrt of mean of variances + variance of means)
        final_mean = torch.mean(mean_predictions, dim=0)
        final_std = torch.sqrt(torch.mean(std_predictions**2, dim=0) + 
                              torch.var(mean_predictions, dim=0))
        
        return final_mean, final_std

class OnlineEnsemble:
    def __init__(self, models: List[nn.Module], learning_rate: float = 0.1):
        """
        Initialize online ensemble with dynamic weighting
        
        Parameters:
        models (List[nn.Module]): List of models to ensemble
        learning_rate (float): Learning rate for weight updates
        """
        self.models = models
        self.num_models = len(models)
        self.learning_rate = learning_rate
        
        # Initialize equal weights
        self.weights = np.array([1.0 / self.num_models] * self.num_models)
    
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Make predictions using online ensemble
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        tuple: (ensemble_prediction, model_weights)
        """
        # Get predictions from all models
        predictions = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                pred = model(x)
                predictions.append(pred)
        
        # Weighted average
        ensemble_pred = torch.zeros_like(predictions[0])
        for i, pred in enumerate(predictions):
            ensemble_pred += self.weights[i] * pred
        
        return ensemble_pred, self.weights.copy()
    
    def update_weights(self, predictions: List[torch.Tensor], target: torch.Tensor):
        """
        Update model weights based on recent performance
        
        Parameters:
        predictions (List[torch.Tensor]): List of predictions from each model
        target (torch.Tensor): Target values
        """
        # Compute losses for each model
        losses = []
        for pred in predictions:
            loss = torch.mean((pred - target) ** 2)
            losses.append(loss.item())
        
        # Convert to numpy array
        losses = np.array(losses)
        
        # Update weights using exponential weighting
        exp_losses = np.exp(-self.learning_rate * losses)
        self.weights = self.weights * exp_losses
        self.weights = self.weights / np.sum(self.weights)  # Normalize
    
    def get_model_weights(self) -> np.ndarray:
        """
        Get current model weights
        
        Returns:
        np.ndarray: Current model weights
        """
        return self.weights.copy()

def compute_ensemble_diversity(models: List[nn.Module], data_loader) -> float:
    """
    Compute diversity among ensemble models
    
    Parameters:
    models (List[nn.Module]): List of models
    data_loader: DataLoader for computing diversity
    
    Returns:
    float: Diversity score
    """
    all_predictions = []
    
    for model in models:
        model.eval()
        model_predictions = []
        
        with torch.no_grad():
            for batch_x, _ in data_loader:
                pred = model(batch_x)
                model_predictions.append(pred.cpu().numpy())
        
        model_predictions = np.concatenate(model_predictions, axis=0)
        all_predictions.append(model_predictions)
    
    # Compute pairwise correlations
    correlations = []
    for i in range(len(all_predictions)):
        for j in range(i + 1, len(all_predictions)):
            corr = np.corrcoef(all_predictions[i].flatten(), 
                              all_predictions[j].flatten())[0, 1]
            correlations.append(corr)
    
    # Diversity is inverse of average correlation
    avg_correlation = np.mean(correlations)
    diversity = 1.0 - avg_correlation
    
    return diversity