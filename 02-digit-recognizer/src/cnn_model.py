"""
CNN Implementation for Digit Recognition
"""
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
import numpy as np

def create_cnn_model(input_shape=(28, 28, 1), num_classes=10):
    """
    Create a CNN model for digit recognition
    
    Parameters:
    input_shape (tuple): Shape of input images
    num_classes (int): Number of output classes
    
    Returns:
    tensorflow.keras.Model: Compiled CNN model
    """
    model = models.Sequential([
        # First convolutional block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second convolutional block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Dense layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

class DigitRecognizerCNN:
    def __init__(self, input_shape=(28, 28, 1), num_classes=10):
        """
        Initialize the CNN digit recognizer
        
        Parameters:
        input_shape (tuple): Shape of input images
        num_classes (int): Number of output classes
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = create_cnn_model(input_shape, num_classes)
    
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              epochs=10, batch_size=128, verbose=1):
        """
        Train the CNN model
        
        Parameters:
        X_train (numpy array): Training images
        y_train (numpy array): Training labels
        X_val (numpy array): Validation images (optional)
        y_val (numpy array): Validation labels (optional)
        epochs (int): Number of training epochs
        batch_size (int): Batch size for training
        verbose (int): Verbosity level
        
        Returns:
        History object from model training
        """
        # Reshape data if needed
        if len(X_train.shape) == 3:
            X_train = X_train.reshape(X_train.shape[0], *self.input_shape)
        
        # Normalize pixel values
        X_train = X_train.astype('float32') / 255.0
        
        # Convert labels to categorical
        y_train_cat = to_categorical(y_train, self.num_classes)
        
        # Prepare validation data if provided
        validation_data = None
        if X_val is not None and y_val is not None:
            if len(X_val.shape) == 3:
                X_val = X_val.reshape(X_val.shape[0], *self.input_shape)
            X_val = X_val.astype('float32') / 255.0
            y_val_cat = to_categorical(y_val, self.num_classes)
            validation_data = (X_val, y_val_cat)
        
        # Train model
        history = self.model.fit(
            X_train, y_train_cat,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=validation_data,
            verbose=verbose
        )
        
        return history
    
    def predict(self, X):
        """
        Make predictions on new data
        
        Parameters:
        X (numpy array): Input images
        
        Returns:
        numpy array: Predicted labels
        """
        # Reshape data if needed
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], *self.input_shape)
        
        # Normalize pixel values
        X = X.astype('float32') / 255.0
        
        # Make predictions
        predictions = self.model.predict(X)
        return np.argmax(predictions, axis=1)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities
        
        Parameters:
        X (numpy array): Input images
        
        Returns:
        numpy array: Prediction probabilities
        """
        # Reshape data if needed
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], *self.input_shape)
        
        # Normalize pixel values
        X = X.astype('float32') / 255.0
        
        # Make predictions
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model on test data
        
        Parameters:
        X_test (numpy array): Test images
        y_test (numpy array): Test labels
        
        Returns:
        tuple: (loss, accuracy)
        """
        # Reshape data if needed
        if len(X_test.shape) == 3:
            X_test = X_test.reshape(X_test.shape[0], *self.input_shape)
        
        # Normalize pixel values
        X_test = X_test.astype('float32') / 255.0
        
        # Convert labels to categorical
        y_test_cat = to_categorical(y_test, self.num_classes)
        
        # Evaluate model
        return self.model.evaluate(X_test, y_test_cat, verbose=0)
    
    def save_model(self, filepath):
        """
        Save the trained model
        
        Parameters:
        filepath (str): Path to save the model
        """
        self.model.save(filepath)
    
    @classmethod
    def load_model(cls, filepath, input_shape=(28, 28, 1), num_classes=10):
        """
        Load a trained model from file
        
        Parameters:
        filepath (str): Path to the saved model
        input_shape (tuple): Shape of input images
        num_classes (int): Number of output classes
        
        Returns:
        DigitRecognizerCNN: Loaded model instance
        """
        # Create instance
        model_instance = cls(input_shape, num_classes)
        
        # Load model
        model_instance.model = models.load_model(filepath)
        
        return model_instance