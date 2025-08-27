"""Main script for Energy Demand Forecasting"""

import argparse
import pandas as pd
import numpy as np
import json
import os
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class EnergyDemandForecaster:
    def __init__(self, input_size=24, hidden_size=64, num_layers=2, output_size=24):
        """Initialize the forecaster model"""
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        
        # Initialize model
        self.model = self._build_model()
        self.scaler = StandardScaler()
        
    def _build_model(self):
        """Build LSTM model for energy demand forecasting"""
        model = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=0.2
        )
        return model
    
    def generate_sample_data(self, n_samples=1000):
        """Generate sample energy demand data"""
        np.random.seed(42)
        
        # Generate timestamps
        timestamps = pd.date_range('2020-01-01', periods=n_samples, freq='H')
        
        # Generate energy demand with daily and weekly patterns
        hours = timestamps.hour
        days_of_week = timestamps.dayofweek
        
        # Base demand with daily pattern (peak during day, low at night)
        daily_pattern = 100 + 50 * np.sin(2 * np.pi * hours / 24)
        
        # Weekly pattern (higher demand on weekdays)
        weekly_pattern = 10 * np.sin(2 * np.pi * days_of_week / 7)
        
        # Random noise
        noise = np.random.normal(0, 10, n_samples)
        
        # Temperature effect (simplified)
        temp_effect = 30 * np.sin(2 * np.pi * np.arange(n_samples) / (24 * 30)) + 70
        
        # Combine patterns
        demand = daily_pattern + weekly_pattern + noise
        demand = np.maximum(demand, 0)  # Ensure non-negative demand
        
        # Create DataFrame
        data = pd.DataFrame({
            'timestamp': timestamps,
            'demand': demand,
            'temperature': temp_effect,
            'hour': hours,
            'day_of_week': days_of_week
        })
        
        return data
    
    def prepare_data(self, df, sequence_length=24, forecast_horizon=24):
        """Prepare data for training"""
        # Extract features
        features = ['demand', 'temperature', 'hour', 'day_of_week']
        data = df[features].values
        
        # Scale data
        scaled_data = self.scaler.fit_transform(data)
        
        # Create sequences
        X, y = [], []
        for i in range(len(scaled_data) - sequence_length - forecast_horizon + 1):
            X.append(scaled_data[i:(i + sequence_length)])
            y.append(scaled_data[(i + sequence_length):(i + sequence_length + forecast_horizon), 0])  # Only demand for target
        
        return np.array(X), np.array(y)
    
    def train(self, X, y, epochs=50, batch_size=32, learning_rate=0.001):
        """Train the model"""
        # Convert to PyTorch tensors
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y)
        
        # Create data loader
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Define loss and optimizer
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Training loop
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                output, _ = self.model(batch_X)
                # Use only the last output for forecasting
                output = output[:, -1, :self.output_size]
                loss = criterion(output, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(dataloader):.4f}')
    
    def forecast(self, X):
        """Generate forecasts"""
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X)
            output, _ = self.model(X_tensor)
            # Use only the last output for forecasting
            output = output[:, -1, :self.output_size]
            return output.numpy()
    
    def evaluate(self, y_true, y_pred):
        """Evaluate model performance"""
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        return {'MAE': mae, 'RMSE': rmse}

def main():
    parser = argparse.ArgumentParser(description="Energy Demand Forecasting")
    parser.add_argument("--mode", choices=["train", "forecast"], default="train")
    parser.add_argument("--dataset", type=str, default="sample")
    parser.add_argument("--model_path", type=str, default="models/energy_forecaster.pth")
    parser.add_argument("--horizon", type=int, default=24)
    
    args = parser.parse_args()
    
    # Initialize forecaster
    forecaster = EnergyDemandForecaster(output_size=args.horizon)
    
    # Generate or load data
    print("Generating sample energy demand data...")
    df = forecaster.generate_sample_data(n_samples=2000)
    print(f"Generated {len(df)} data points")
    
    # Prepare data
    print("Preparing data for training...")
    X, y = forecaster.prepare_data(df, sequence_length=24, forecast_horizon=args.horizon)
    print(f"Prepared {len(X)} sequences")
    
    if args.mode == "train":
        # Split data
        train_size = int(0.8 * len(X))
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        # Train model
        print("Training model...")
        forecaster.train(X_train, y_train, epochs=50)
        
        # Evaluate model
        print("Evaluating model...")
        y_pred = forecaster.forecast(X_test)
        metrics = forecaster.evaluate(y_test, y_pred)
        print(f"Evaluation Metrics: {metrics}")
        
        # Save model
        os.makedirs('models', exist_ok=True)
        torch.save(forecaster.model.state_dict(), args.model_path)
        print(f"Model saved to {args.model_path}")
        
    elif args.mode == "forecast":
        # Load model
        if os.path.exists(args.model_path):
            forecaster.model.load_state_dict(torch.load(args.model_path))
            print(f"Model loaded from {args.model_path}")
        else:
            print("No trained model found. Training a new model...")
            # Split data
            train_size = int(0.8 * len(X))
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]
            
            # Train model
            forecaster.train(X_train, y_train, epochs=50)
        
        # Generate forecast
        print("Generating forecast...")
        last_sequence = X[-1:]  # Use the last sequence for forecasting
        forecast = forecaster.forecast(last_sequence)
        
        # Inverse transform to get actual values
        forecast_actual = forecaster.scaler.inverse_transform(
            np.concatenate([np.zeros((len(forecast), forecaster.scaler.n_features_in_-1)), forecast], axis=1)
        )[:, 0]
        
        print("24-hour Energy Demand Forecast:")
        for i, demand in enumerate(forecast_actual):
            print(f"Hour {i+1}: {demand:.2f} MW")
        
        # Save forecast
        os.makedirs('outputs', exist_ok=True)
        forecast_df = pd.DataFrame({
            'hour': range(1, len(forecast_actual) + 1),
            'demand_forecast': forecast_actual
        })
        forecast_df.to_csv('outputs/energy_forecast.csv', index=False)
        print("Forecast saved to outputs/energy_forecast.csv")

if __name__ == "__main__":
    main()