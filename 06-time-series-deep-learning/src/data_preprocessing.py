"""
Data Preprocessing Module for Time Series Forecasting
"""
import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import warnings

class TimeSeriesPreprocessor:
    def __init__(self, scaler_type='standard'):
        """
        Initialize time series preprocessor
        
        Parameters:
        scaler_type (str): Type of scaler ('standard' or 'minmax')
        """
        self.scaler_type = scaler_type
        self.scaler = None
        self.feature_names = None
    
    def fit_scaler(self, data):
        """
        Fit scaler to data
        
        Parameters:
        data (numpy array or pandas DataFrame): Training data
        
        Returns:
        self: Fitted preprocessor
        """
        # Convert to numpy array if needed
        if isinstance(data, pd.DataFrame):
            self.feature_names = data.columns.tolist()
            data = data.values
        
        # Initialize scaler
        if self.scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif self.scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unsupported scaler type: {self.scaler_type}")
        
        # Fit scaler
        self.scaler.fit(data)
        
        return self
    
    def transform(self, data):
        """
        Transform data using fitted scaler
        
        Parameters:
        data (numpy array or pandas DataFrame): Data to transform
        
        Returns:
        numpy array: Transformed data
        """
        if self.scaler is None:
            raise ValueError("Scaler not fitted. Call fit_scaler() first.")
        
        # Convert to numpy array if needed
        if isinstance(data, pd.DataFrame):
            data = data.values
        
        # Transform data
        scaled_data = self.scaler.transform(data)
        
        return scaled_data
    
    def inverse_transform(self, scaled_data):
        """
        Inverse transform scaled data
        
        Parameters:
        scaled_data (numpy array): Scaled data to inverse transform
        
        Returns:
        numpy array: Original scale data
        """
        if self.scaler is None:
            raise ValueError("Scaler not fitted. Call fit_scaler() first.")
        
        # Inverse transform
        original_data = self.scaler.inverse_transform(scaled_data)
        
        return original_data
    
    def create_sequences(self, data, seq_length, horizon=1, stride=1):
        """
        Create sequences for time series forecasting
        
        Parameters:
        data (numpy array): Time series data
        seq_length (int): Length of input sequences
        horizon (int): Forecasting horizon
        stride (int): Stride between sequences
        
        Returns:
        tuple: (X, y) sequences
        """
        X, y = [], []
        
        for i in range(0, len(data) - seq_length - horizon + 1, stride):
            # Input sequence
            X.append(data[i:(i + seq_length)])
            
            # Output sequence
            y.append(data[(i + seq_length):(i + seq_length + horizon)])
        
        return np.array(X), np.array(y)
    
    def create_sliding_windows(self, data, window_size, horizon=1, step_size=1):
        """
        Create sliding windows for time series analysis
        
        Parameters:
        data (numpy array): Time series data
        window_size (int): Size of sliding window
        horizon (int): Forecasting horizon
        step_size (int): Step size for sliding window
        
        Returns:
        tuple: (windows, targets) sliding windows
        """
        windows = []
        targets = []
        
        for i in range(0, len(data) - window_size - horizon + 1, step_size):
            window = data[i:(i + window_size)]
            target = data[(i + window_size):(i + window_size + horizon)]
            
            windows.append(window)
            targets.append(target)
        
        return np.array(windows), np.array(targets)

class FeatureEngineer:
    def __init__(self):
        """Initialize feature engineer"""
        pass
    
    def add_time_features(self, df, date_column):
        """
        Add time-based features to dataframe
        
        Parameters:
        df (pandas DataFrame): Input dataframe
        date_column (str): Name of date column
        
        Returns:
        pandas DataFrame: DataFrame with time features
        """
        df = df.copy()
        
        # Convert to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
            df[date_column] = pd.to_datetime(df[date_column])
        
        # Extract time features
        df['year'] = df[date_column].dt.year
        df['month'] = df[date_column].dt.month
        df['day'] = df[date_column].dt.day
        df['dayofweek'] = df[date_column].dt.dayofweek
        df['dayofyear'] = df[date_column].dt.dayofyear
        df['weekofyear'] = df[date_column].dt.isocalendar().week
        df['quarter'] = df[date_column].dt.quarter
        
        # Cyclical encoding for periodic features
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['day_sin'] = np.sin(2 * np.pi * df['day'] / 31)
        df['day_cos'] = np.cos(2 * np.pi * df['day'] / 31)
        df['dayofweek_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
        df['dayofweek_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
        
        return df
    
    def add_lag_features(self, df, target_column, lags=[1, 2, 3, 7, 14]):
        """
        Add lag features to dataframe
        
        Parameters:
        df (pandas DataFrame): Input dataframe
        target_column (str): Name of target column
        lags (list): List of lag values
        
        Returns:
        pandas DataFrame: DataFrame with lag features
        """
        df = df.copy()
        
        for lag in lags:
            df[f'{target_column}_lag_{lag}'] = df[target_column].shift(lag)
        
        return df
    
    def add_rolling_features(self, df, target_column, windows=[3, 7, 14, 30]):
        """
        Add rolling statistics features to dataframe
        
        Parameters:
        df (pandas DataFrame): Input dataframe
        target_column (str): Name of target column
        windows (list): List of window sizes
        
        Returns:
        pandas DataFrame: DataFrame with rolling features
        """
        df = df.copy()
        
        for window in windows:
            df[f'{target_column}_rolling_mean_{window}'] = df[target_column].rolling(window=window).mean()
            df[f'{target_column}_rolling_std_{window}'] = df[target_column].rolling(window=window).std()
            df[f'{target_column}_rolling_min_{window}'] = df[target_column].rolling(window=window).min()
            df[f'{target_column}_rolling_max_{window}'] = df[target_column].rolling(window=window).max()
        
        return df
    
    def add_differencing_features(self, df, target_column, diffs=[1, 2]):
        """
        Add differencing features to dataframe
        
        Parameters:
        df (pandas DataFrame): Input dataframe
        target_column (str): Name of target column
        diffs (list): List of difference orders
        
        Returns:
        pandas DataFrame: DataFrame with differencing features
        """
        df = df.copy()
        
        for diff in diffs:
            df[f'{target_column}_diff_{diff}'] = df[target_column].diff(diff)
        
        return df

class DataAugmenter:
    def __init__(self):
        """Initialize data augmenter"""
        pass
    
    def add_noise(self, data, noise_factor=0.01):
        """
        Add noise to time series data
        
        Parameters:
        data (numpy array): Time series data
        noise_factor (float): Factor to control noise level
        
        Returns:
        numpy array: Noisy data
        """
        noise = np.random.normal(0, noise_factor, data.shape)
        noisy_data = data + noise
        return noisy_data
    
    def time_warping(self, data, scale_factor=1.0):
        """
        Apply time warping to time series data
        
        Parameters:
        data (numpy array): Time series data
        scale_factor (float): Factor to control time scaling
        
        Returns:
        numpy array: Time-warped data
        """
        # This is a simplified implementation
        # In practice, you might use more sophisticated interpolation
        length = len(data)
        indices = np.linspace(0, length-1, int(length * scale_factor))
        if len(indices) > length:
            indices = indices[:length]
        elif len(indices) < length:
            # Pad with last value
            indices = np.pad(indices, (0, length - len(indices)), 
                           mode='constant', constant_values=indices[-1])
        
        # Interpolate
        warped_data = np.interp(np.arange(length), indices, 
                              data[:len(indices)] if len(indices) <= length else data)
        return warped_data.reshape(-1, 1) if data.ndim == 1 else warped_data
    
    def magnitude_warping(self, data, sigma=0.2):
        """
        Apply magnitude warping to time series data
        
        Parameters:
        data (numpy array): Time series data
        sigma (float): Standard deviation for warping
        
        Returns:
        numpy array: Magnitude-warped data
        """
        # Generate smooth warping function
        length = len(data)
        random_curve = np.random.normal(1, sigma, length)
        # Smooth the curve
        random_curve = np.convolve(random_curve, np.ones(5)/5, mode='same')
        
        # Apply warping
        warped_data = data * random_curve.reshape(-1, 1) if data.ndim > 1 else data * random_curve
        
        return warped_data

def split_time_series(data, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Split time series data into train, validation, and test sets
    
    Parameters:
    data (numpy array): Time series data
    train_ratio (float): Proportion of data for training
    val_ratio (float): Proportion of data for validation
    test_ratio (float): Proportion of data for testing
    
    Returns:
    tuple: (train_data, val_data, test_data) splits
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        warnings.warn("Ratios do not sum to 1.0, normalizing...")
        total = train_ratio + val_ratio + test_ratio
        train_ratio /= total
        val_ratio /= total
        test_ratio /= total
    
    n = len(data)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]
    
    return train_data, val_data, test_data

def create_dataloader(X, y, batch_size=32, shuffle=True):
    """
    Create PyTorch DataLoader from numpy arrays
    
    Parameters:
    X (numpy array): Input data
    y (numpy array): Target data
    batch_size (int): Batch size
    shuffle (bool): Whether to shuffle data
    
    Returns:
    torch.utils.data.DataLoader: DataLoader object
    """
    from torch.utils.data import TensorDataset, DataLoader
    
    # Convert to tensors
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.FloatTensor(y)
    
    # Create dataset
    dataset = TensorDataset(X_tensor, y_tensor)
    
    # Create dataloader
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    return dataloader