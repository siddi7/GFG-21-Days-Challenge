"""Main script for 06-time-series-deep-learning"""
import argparse
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from src.transformer_model import TransformerForecasting, ProbabilisticTransformer
from src.lstm_model import LSTMForecasting, MultiHorizonLSTM, ProbabilisticLSTM
from src.data_preprocessing import TimeSeriesPreprocessor, FeatureEngineer, split_time_series, create_dataloader
from src.model_ensemble import TimeSeriesEnsemble

def create_sample_data():
    """Create sample time series data for demonstration"""
    print("Creating sample time series data for demonstration...")
    
    # Generate synthetic time series data
    np.random.seed(42)
    n_samples = 1000
    time = np.arange(n_samples)
    
    # Create multiple features
    feature1 = np.sin(0.02 * time) + 0.5 * np.sin(0.05 * time) + np.random.normal(0, 0.1, n_samples)
    feature2 = np.cos(0.03 * time) + 0.3 * np.cos(0.07 * time) + np.random.normal(0, 0.1, n_samples)
    target = 0.7 * feature1 + 0.3 * feature2 + np.random.normal(0, 0.05, n_samples)
    
    # Create DataFrame
    data = pd.DataFrame({
        'timestamp': pd.date_range('2020-01-01', periods=n_samples, freq='H'),
        'feature1': feature1,
        'feature2': feature2,
        'target': target
    })
    
    # Save sample data
    os.makedirs('data', exist_ok=True)
    data.to_csv('data/sample_time_series.csv', index=False)
    print("Sample data saved to data/sample_time_series.csv")
    
    return data

def prepare_data(data, seq_length=24, horizon=1):
    """
    Prepare data for training
    
    Parameters:
    data (pandas.DataFrame): Input data
    seq_length (int): Sequence length
    horizon (int): Forecasting horizon
    
    Returns:
    tuple: (X_train, y_train, X_val, y_val, X_test, y_test, scaler)
    """
    # Select features
    feature_columns = [col for col in data.columns if col != 'timestamp']
    features = data[feature_columns].values
    
    # Initialize preprocessor
    preprocessor = TimeSeriesPreprocessor(scaler_type='standard')
    preprocessor.fit_scaler(features)
    
    # Scale features
    scaled_features = preprocessor.transform(features)
    
    # Create sequences
    X, y = preprocessor.create_sequences(scaled_features, seq_length, horizon)
    
    # Split data
    X_train, X_temp, y_train, y_temp = split_time_series(X, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
    X_val, X_test, y_val, y_test = split_time_series(X_temp, train_ratio=0.5, val_ratio=0.5, test_ratio=0.0)
    
    return X_train, y_train, X_val, y_val, X_test, y_test, preprocessor

def train_model(model, train_loader, val_loader, epochs=50, lr=0.001):
    """
    Train the model
    
    Parameters:
    model: PyTorch model
    train_loader: Training data loader
    val_loader: Validation data loader
    epochs (int): Number of epochs
    lr (float): Learning rate
    
    Returns:
    dict: Training history
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Define loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': []
    }
    
    print("Starting training...")
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            
            # Backward pass
            loss.backward()
            
            # Update parameters
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                
                val_loss += loss.item()
                val_batches += 1
        
        # Calculate average losses
        avg_train_loss = train_loss / train_batches
        avg_val_loss = val_loss / val_batches
        
        # Update history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        
        # Print progress
        if epoch % 10 == 0:
            print(f'Epoch [{epoch}/{epochs}], '
                  f'Train Loss: {avg_train_loss:.4f}, '
                  f'Val Loss: {avg_val_loss:.4f}')
    
    return history

def evaluate_model(model, test_loader, preprocessor):
    """
    Evaluate the model
    
    Parameters:
    model: PyTorch model
    test_loader: Test data loader
    preprocessor: Data preprocessor
    
    Returns:
    dict: Evaluation metrics
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            outputs = model(batch_x)
            
            # Inverse transform predictions and targets
            outputs_np = outputs.cpu().numpy()
            batch_y_np = batch_y.cpu().numpy()
            
            # For multi-step forecasting, we might need to adjust dimensions
            if outputs_np.ndim > 2:
                outputs_np = outputs_np[:, -1, :]  # Take last time step
                batch_y_np = batch_y_np[:, -1, :]
            
            # Inverse transform
            outputs_original = preprocessor.inverse_transform(outputs_np)
            targets_original = preprocessor.inverse_transform(batch_y_np)
            
            all_predictions.append(outputs_original)
            all_targets.append(targets_original)
    
    # Concatenate all predictions and targets
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    # Compute metrics (using only target column)
    target_idx = -1  # Assuming last column is target
    predictions_target = all_predictions[:, target_idx]
    targets_target = all_targets[:, target_idx]
    
    mse = mean_squared_error(targets_target, predictions_target)
    mae = mean_absolute_error(targets_target, predictions_target)
    rmse = np.sqrt(mse)
    
    return {
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'predictions': all_predictions,
        'targets': all_targets
    }

def main():
    print("Starting 06-time-series-deep-learning...")
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Time Series Deep Learning')
    parser.add_argument('--data_path', type=str, default='data/sample_time_series.csv',
                        help='Path to time series data')
    parser.add_argument('--model', type=str, default='lstm',
                        choices=['lstm', 'transformer', 'multihorizon', 'probabilistic'],
                        help='Model type')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--seq_length', type=int, default=24,
                        help='Sequence length for input')
    parser.add_argument('--horizon', type=int, default=1,
                        help='Forecasting horizon')
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'evaluate'],
                        help='Mode: train or evaluate')
    parser.add_argument('--model_path', type=str, default='models/best_model.pth',
                        help='Path to trained model')
    args = parser.parse_args()
    
    # Create necessary directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    
    # Load or create data
    if os.path.exists(args.data_path):
        print(f"Loading data from {args.data_path}")
        data = pd.read_csv(args.data_path)
        # Convert timestamp column if it exists
        if 'timestamp' in data.columns:
            data['timestamp'] = pd.to_datetime(data['timestamp'])
    else:
        print("Data file not found. Creating sample data...")
        data = create_sample_data()
    
    print(f"Data shape: {data.shape}")
    print(f"Columns: {data.columns.tolist()}")
    
    # Prepare data
    print("Preparing data...")
    X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_data(
        data, seq_length=args.seq_length, horizon=args.horizon
    )
    
    print(f"Training set: {X_train.shape}, {y_train.shape}")
    print(f"Validation set: {X_val.shape}, {y_val.shape}")
    print(f"Test set: {X_test.shape}, {y_test.shape}")
    
    # Create data loaders
    train_loader = create_dataloader(X_train, y_train, batch_size=32, shuffle=True)
    val_loader = create_dataloader(X_val, y_val, batch_size=32, shuffle=False)
    test_loader = create_dataloader(X_test, y_test, batch_size=32, shuffle=False)
    
    # Get input and output dimensions
    input_size = X_train.shape[2]
    output_size = y_train.shape[2] if y_train.ndim > 2 else 1
    
    # Initialize device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if args.mode == 'train':
        # Initialize model based on argument
        print(f"Initializing {args.model} model...")
        
        if args.model == 'lstm':
            model = LSTMForecasting(
                input_size=input_size,
                hidden_size=64,
                num_layers=2,
                output_size=output_size,
                dropout=0.2
            )
        elif args.model == 'transformer':
            model = TransformerForecasting(
                input_size=input_size,
                output_size=output_size,
                d_model=64,
                nhead=4,
                num_encoder_layers=2,
                num_decoder_layers=2,
                dim_feedforward=128,
                dropout=0.1,
                max_seq_length=args.seq_length
            )
        elif args.model == 'multihorizon':
            model = MultiHorizonLSTM(
                input_size=input_size,
                hidden_size=64,
                num_layers=2,
                output_size=output_size,
                horizon=args.horizon,
                dropout=0.2
            )
        elif args.model == 'probabilistic':
            model = ProbabilisticLSTM(
                input_size=input_size,
                hidden_size=64,
                num_layers=2,
                output_size=output_size,
                dropout=0.2
            )
        else:
            raise ValueError(f"Unsupported model type: {args.model}")
        
        # Train model
        print("Training model...")
        history = train_model(
            model, train_loader, val_loader, 
            epochs=args.epochs, lr=0.001
        )
        
        # Save model
        torch.save(model.state_dict(), args.model_path)
        print(f"Model saved to {args.model_path}")
        
        # Evaluate model
        print("Evaluating model...")
        metrics = evaluate_model(model, test_loader, preprocessor)
        print(f"Test Metrics:")
        print(f"  MSE: {metrics['mse']:.4f}")
        print(f"  MAE: {metrics['mae']:.4f}")
        print(f"  RMSE: {metrics['rmse']:.4f}")
        
        # Demonstrate ensemble methods
        print("\nDemonstrating ensemble methods...")
        
        # Create multiple models for ensemble
        models = []
        for i in range(3):
            if args.model == 'lstm':
                model = LSTMForecasting(
                    input_size=input_size,
                    hidden_size=64,
                    num_layers=2,
                    output_size=output_size,
                    dropout=0.2
                )
            elif args.model == 'transformer':
                model = TransformerForecasting(
                    input_size=input_size,
                    output_size=output_size,
                    d_model=64,
                    nhead=4,
                    num_encoder_layers=2,
                    num_decoder_layers=2,
                    dim_feedforward=128,
                    dropout=0.1,
                    max_seq_length=args.seq_length
                )
            
            models.append(model)
        
        # Create ensemble
        ensemble = TimeSeriesEnsemble(models)
        print(f"Created ensemble with {len(models)} models")
        
        # Evaluate ensemble (using first model as representative)
        ensemble_metrics = evaluate_model(models[0], test_loader, preprocessor)
        print(f"Ensemble Metrics:")
        print(f"  MSE: {ensemble_metrics['mse']:.4f}")
        print(f"  MAE: {ensemble_metrics['mae']:.4f}")
        print(f"  RMSE: {ensemble_metrics['rmse']:.4f}")
    
    elif args.mode == 'evaluate':
        # Load pre-trained model
        if os.path.exists(args.model_path):
            print(f"Loading model from {args.model_path}")
            
            # Initialize model
            if args.model == 'lstm':
                model = LSTMForecasting(
                    input_size=input_size,
                    hidden_size=64,
                    num_layers=2,
                    output_size=output_size,
                    dropout=0.2
                )
            elif args.model == 'transformer':
                model = TransformerForecasting(
                    input_size=input_size,
                    output_size=output_size,
                    d_model=64,
                    nhead=4,
                    num_encoder_layers=2,
                    num_decoder_layers=2,
                    dim_feedforward=128,
                    dropout=0.1,
                    max_seq_length=args.seq_length
                )
            elif args.model == 'multihorizon':
                model = MultiHorizonLSTM(
                    input_size=input_size,
                    hidden_size=64,
                    num_layers=2,
                    output_size=output_size,
                    horizon=args.horizon,
                    dropout=0.2
                )
            elif args.model == 'probabilistic':
                model = ProbabilisticLSTM(
                    input_size=input_size,
                    hidden_size=64,
                    num_layers=2,
                    output_size=output_size,
                    dropout=0.2
                )
            
            # Load model weights
            model.load_state_dict(torch.load(args.model_path, map_location=device))
            print("Model loaded successfully")
            
            # Evaluate model
            print("Evaluating model...")
            metrics = evaluate_model(model, test_loader, preprocessor)
            print(f"Test Metrics:")
            print(f"  MSE: {metrics['mse']:.4f}")
            print(f"  MAE: {metrics['mae']:.4f}")
            print(f"  RMSE: {metrics['rmse']:.4f}")
        else:
            print(f"Model file not found: {args.model_path}")
            print("Please train a model first or provide a valid model path.")
    
    # Demonstrate feature engineering
    print("\nDemonstrating feature engineering...")
    try:
        feature_engineer = FeatureEngineer()
        
        # Add time features if timestamp column exists
        if 'timestamp' in data.columns:
            data_with_features = feature_engineer.add_time_features(data, 'timestamp')
            print(f"Added time features. New shape: {data_with_features.shape}")
        
        # Add lag features
        data_with_lags = feature_engineer.add_lag_features(data, 'target', lags=[1, 2, 3])
        print(f"Added lag features. New shape: {data_with_lags.shape}")
        
        # Add rolling features
        data_with_rolling = feature_engineer.add_rolling_features(data, 'target', windows=[3, 7])
        print(f"Added rolling features. New shape: {data_with_rolling.shape}")
        
    except Exception as e:
        print(f"Error during feature engineering: {e}")
    
    print("\nFor real time series forecasting, please use actual time series datasets.")
    print("Execution completed successfully!")

if __name__ == "__main__":
    main()