"""
Data Loader Module for Digit Recognizer
"""
import numpy as np
from tensorflow.keras.datasets import mnist
from sklearn.model_selection import train_test_split
import cv2

def load_mnist_data():
    """
    Load and preprocess MNIST dataset
    
    Returns:
    tuple: (X_train, y_train, X_test, y_test)
    """
    # Load MNIST data
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    return X_train, y_train, X_test, y_test

def preprocess_data(X, y, normalize=True, reshape=True):
    """
    Preprocess the data
    
    Parameters:
    X (numpy array): Input images
    y (numpy array): Labels
    normalize (bool): Whether to normalize pixel values
    reshape (bool): Whether to reshape images
    
    Returns:
    tuple: Preprocessed (X, y)
    """
    # Normalize pixel values to [0, 1]
    if normalize:
        X = X.astype('float32') / 255.0
    
    # Reshape images to add channel dimension
    if reshape and len(X.shape) == 3:
        X = X.reshape(X.shape[0], X.shape[1], X.shape[2], 1)
    
    return X, y

def augment_data(X, y, augmentation_factor=0.2):
    """
    Apply data augmentation to increase dataset size
    
    Parameters:
    X (numpy array): Input images
    y (numpy array): Labels
    augmentation_factor (float): Fraction of data to augment
    
    Returns:
    tuple: Augmented (X, y)
    """
    num_samples = X.shape[0]
    num_to_augment = int(num_samples * augmentation_factor)
    
    # Randomly select samples to augment
    indices = np.random.choice(num_samples, num_to_augment, replace=False)
    
    augmented_images = []
    augmented_labels = []
    
    for idx in indices:
        image = X[idx]
        label = y[idx]
        
        # Apply random transformations
        # Rotation
        angle = np.random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((14, 14), angle, 1)
        rotated = cv2.warpAffine(image, M, (28, 28))
        
        # Translation
        tx = np.random.uniform(-3, 3)
        ty = np.random.uniform(-3, 3)
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        translated = cv2.warpAffine(rotated, M, (28, 28))
        
        # Add to augmented data
        augmented_images.append(translated)
        augmented_labels.append(label)
    
    # Combine original and augmented data
    X_augmented = np.concatenate([X, np.array(augmented_images)], axis=0)
    y_augmented = np.concatenate([y, np.array(augmented_labels)], axis=0)
    
    return X_augmented, y_augmented

def create_train_val_split(X, y, val_size=0.2, random_state=42):
    """
    Create train-validation split
    
    Parameters:
    X (numpy array): Input data
    y (numpy array): Labels
    val_size (float): Fraction of data for validation
    random_state (int): Random seed for reproducibility
    
    Returns:
    tuple: (X_train, X_val, y_train, y_val)
    """
    return train_test_split(X, y, test_size=val_size, random_state=random_state)