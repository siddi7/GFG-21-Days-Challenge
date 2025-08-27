"""Main script for 02-digit-recognizer"""
import numpy as np
import os
from tensorflow.keras.utils import to_categorical

# Import custom modules
from src.data_loader import load_mnist_data, preprocess_data, augment_data, create_train_val_split
from src.neural_network import NeuralNetwork
from src.cnn_model import DigitRecognizerCNN
from src.visualization import plot_sample_images, plot_training_history, visualize_predictions

def create_sample_data():
    """Create sample data for demonstration"""
    print("Creating sample data for demonstration...")
    
    # Create sample data that mimics MNIST
    X_train = np.random.rand(1000, 28, 28) * 255
    y_train = np.random.randint(0, 10, 1000)
    X_test = np.random.rand(200, 28, 28) * 255
    y_test = np.random.randint(0, 10, 200)
    
    return X_train, y_train, X_test, y_test

def main():
    print("Starting 02-digit-recognizer...")
    
    try:
        # Load MNIST data
        print("Loading MNIST dataset...")
        X_train, y_train, X_test, y_test = load_mnist_data()
        print(f"Loaded {len(X_train)} training samples and {len(X_test)} test samples")
    except Exception as e:
        print(f"Error loading MNIST data: {e}")
        print("Creating sample data for demonstration...")
        X_train, y_train, X_test, y_test = create_sample_data()
    
    # Preprocess data
    print("Preprocessing data...")
    X_train, y_train = preprocess_data(X_train, y_train)
    X_test, y_test = preprocess_data(X_test, y_test)
    
    # Visualize sample images
    print("Visualizing sample images...")
    plot_sample_images(X_train, y_train, num_samples=10)
    
    # Create train-validation split
    X_train, X_val, y_train, y_val = create_train_val_split(X_train, y_train, val_size=0.2)
    
    # Apply data augmentation
    print("Applying data augmentation...")
    X_train_aug, y_train_aug = augment_data(X_train, y_train, augmentation_factor=0.3)
    print(f"Augmented training data: {len(X_train_aug)} samples")
    
    # Train Neural Network from scratch
    print("\nTraining Neural Network from scratch...")
    # Reshape data for neural network (flatten images)
    X_train_flat = X_train_aug.reshape(X_train_aug.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    # Create and train neural network
    nn_model = NeuralNetwork(
        input_size=784,  # 28*28
        hidden_size=128,
        output_size=10,
        learning_rate=0.01
    )
    
    # Convert labels to one-hot encoding
    y_train_onehot = to_categorical(y_train_aug, 10)
    
    # Train the model
    costs = nn_model.fit(X_train_flat[:500], y_train_onehot[:500], epochs=500, print_cost=False)
    print("Neural Network training completed.")
    
    # Evaluate neural network
    nn_predictions = nn_model.predict(X_test_flat[:100])
    nn_accuracy = np.mean(nn_predictions == y_test[:100])
    print(f"Neural Network accuracy on test set: {nn_accuracy:.4f}")
    
    # Train CNN model
    print("\nTraining CNN model...")
    cnn_model = DigitRecognizerCNN()
    
    # Train the CNN
    history = cnn_model.train(
        X_train_aug[:1000], y_train_aug[:1000],
        X_val[:200], y_val[:200],
        epochs=5,
        batch_size=32,
        verbose=1
    )
    
    print("CNN training completed.")
    
    # Plot training history
    print("Plotting training history...")
    plot_training_history(history)
    
    # Evaluate CNN model
    loss, cnn_accuracy = cnn_model.evaluate(X_test[:200], y_test[:200])
    print(f"CNN accuracy on test set: {cnn_accuracy:.4f}")
    
    # Make predictions with CNN
    cnn_predictions = cnn_model.predict(X_test[:50])
    
    # Visualize predictions
    print("Visualizing predictions...")
    visualize_predictions(X_test[:50], y_test[:50], cnn_predictions)
    
    # Save models
    print("Saving models...")
    os.makedirs('models', exist_ok=True)
    
    # Save neural network model
    nn_model.save_model(os.path.join('models', 'nn_model.pkl'))
    
    # Save CNN model
    cnn_model.save_model(os.path.join('models', 'cnn_model.h5'))
    
    print("Models saved successfully!")
    
    # Compare model performances
    print("\nModel Performance Comparison:")
    print(f"Neural Network Accuracy: {nn_accuracy:.4f}")
    print(f"CNN Accuracy: {cnn_accuracy:.4f}")
    
    if cnn_accuracy > nn_accuracy:
        print("CNN model performs better on this dataset.")
    else:
        print("Neural Network model performs better on this dataset.")
    
    print("\nFor interactive drawing and prediction, please run the app.py file with Streamlit.")
    print("Execution completed successfully!")

if __name__ == "__main__":
    main()