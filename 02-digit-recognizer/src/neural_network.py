"""
Neural Network Implementation from Scratch for Digit Recognition
"""
import numpy as np
import pickle

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        """
        Initialize the neural network
        
        Parameters:
        input_size (int): Number of input features
        hidden_size (int): Number of neurons in hidden layer
        output_size (int): Number of output classes
        learning_rate (float): Learning rate for gradient descent
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        
        # Initialize weights and biases
        self.W1 = np.random.randn(self.input_size, self.hidden_size) * 0.01
        self.b1 = np.zeros((1, self.hidden_size))
        self.W2 = np.random.randn(self.hidden_size, self.output_size) * 0.01
        self.b2 = np.zeros((1, self.output_size))
    
    def relu(self, Z):
        """ReLU activation function"""
        return np.maximum(0, Z)
    
    def relu_derivative(self, Z):
        """Derivative of ReLU activation function"""
        return Z > 0
    
    def softmax(self, Z):
        """Softmax activation function"""
        exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
    
    def forward_propagation(self, X):
        """
        Perform forward propagation
        
        Parameters:
        X (numpy array): Input data of shape (m, n) where m is number of samples
        
        Returns:
        Dictionary containing intermediate values
        """
        Z1 = np.dot(X, self.W1) + self.b1
        A1 = self.relu(Z1)
        Z2 = np.dot(A1, self.W2) + self.b2
        A2 = self.softmax(Z2)
        
        cache = {
            "Z1": Z1,
            "A1": A1,
            "Z2": Z2,
            "A2": A2
        }
        
        return A2, cache
    
    def compute_cost(self, Y_pred, Y_true):
        """
        Compute cross-entropy cost
        
        Parameters:
        Y_pred (numpy array): Predicted probabilities
        Y_true (numpy array): True labels (one-hot encoded)
        
        Returns:
        float: Cost value
        """
        m = Y_true.shape[0]
        cost = -np.sum(Y_true * np.log(Y_pred + 1e-8)) / m
        return cost
    
    def backward_propagation(self, X, Y, cache):
        """
        Perform backward propagation
        
        Parameters:
        X (numpy array): Input data
        Y (numpy array): True labels (one-hot encoded)
        cache (dict): Intermediate values from forward propagation
        
        Returns:
        Dictionary containing gradients
        """
        m = X.shape[0]
        
        # Retrieve values from cache
        A1 = cache['A1']
        A2 = cache['A2']
        
        # Compute gradients
        dZ2 = A2 - Y
        dW2 = np.dot(A1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m
        
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.relu_derivative(cache['Z1'])
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m
        
        gradients = {
            "dW1": dW1,
            "db1": db1,
            "dW2": dW2,
            "db2": db2
        }
        
        return gradients
    
    def update_parameters(self, gradients):
        """
        Update parameters using gradient descent
        
        Parameters:
        gradients (dict): Gradients computed in backward propagation
        """
        self.W1 -= self.learning_rate * gradients['dW1']
        self.b1 -= self.learning_rate * gradients['db1']
        self.W2 -= self.learning_rate * gradients['dW2']
        self.b2 -= self.learning_rate * gradients['db2']
    
    def fit(self, X, Y, epochs=1000, print_cost=True):
        """
        Train the neural network
        
        Parameters:
        X (numpy array): Training data
        Y (numpy array): Training labels (one-hot encoded)
        epochs (int): Number of training epochs
        print_cost (bool): Whether to print cost during training
        """
        costs = []
        
        for i in range(epochs):
            # Forward propagation
            A2, cache = self.forward_propagation(X)
            
            # Compute cost
            cost = self.compute_cost(A2, Y)
            
            # Backward propagation
            gradients = self.backward_propagation(X, Y, cache)
            
            # Update parameters
            self.update_parameters(gradients)
            
            # Print cost every 100 iterations
            if print_cost and i % 100 == 0:
                print(f"Cost after iteration {i}: {cost}")
                costs.append(cost)
        
        return costs
    
    def predict(self, X):
        """
        Make predictions on new data
        
        Parameters:
        X (numpy array): Input data
        
        Returns:
        numpy array: Predicted labels
        """
        A2, _ = self.forward_propagation(X)
        predictions = np.argmax(A2, axis=1)
        return predictions
    
    def predict_proba(self, X):
        """
        Get prediction probabilities
        
        Parameters:
        X (numpy array): Input data
        
        Returns:
        numpy array: Prediction probabilities
        """
        A2, _ = self.forward_propagation(X)
        return A2
    
    def save_model(self, filepath):
        """
        Save the trained model to a file
        
        Parameters:
        filepath (str): Path to save the model
        """
        model_data = {
            'W1': self.W1,
            'b1': self.b1,
            'W2': self.W2,
            'b2': self.b2,
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'output_size': self.output_size,
            'learning_rate': self.learning_rate
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    @classmethod
    def load_model(cls, filepath):
        """
        Load a trained model from a file
        
        Parameters:
        filepath (str): Path to the saved model
        
        Returns:
        NeuralNetwork: Loaded model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        # Create new instance
        model = cls(
            model_data['input_size'],
            model_data['hidden_size'],
            model_data['output_size'],
            model_data['learning_rate']
        )
        
        # Load parameters
        model.W1 = model_data['W1']
        model.b1 = model_data['b1']
        model.W2 = model_data['W2']
        model.b2 = model_data['b2']
        
        return model