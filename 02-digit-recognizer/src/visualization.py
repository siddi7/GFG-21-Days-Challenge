"""
Visualization Module for Digit Recognizer
"""
import matplotlib.pyplot as plt
import numpy as np
import cv2

def plot_sample_images(X, y, num_samples=10):
    """
    Plot sample images from the dataset
    
    Parameters:
    X (numpy array): Image data
    y (numpy array): Labels
    num_samples (int): Number of samples to plot
    """
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    
    for i in range(num_samples):
        if len(X.shape) == 4:  # If images have channel dimension
            img = X[i].reshape(28, 28)
        else:
            img = X[i]
        
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f'Label: {y[i]}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

def plot_training_history(history):
    """
    Plot training history (loss and accuracy)
    
    Parameters:
    history: History object from model training
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot training & validation accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    if 'val_accuracy' in history.history:
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    
    # Plot training & validation loss
    ax2.plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

def visualize_predictions(X, y_true, y_pred, num_samples=10):
    """
    Visualize model predictions
    
    Parameters:
    X (numpy array): Image data
    y_true (numpy array): True labels
    y_pred (numpy array): Predicted labels
    num_samples (int): Number of samples to visualize
    """
    # Select random samples
    indices = np.random.choice(len(X), num_samples, replace=False)
    
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.ravel()
    
    for i, idx in enumerate(indices):
        if len(X.shape) == 4:  # If images have channel dimension
            img = X[idx].reshape(28, 28)
        else:
            img = X[idx]
        
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f'True: {y_true[idx]}, Pred: {y_pred[idx]}')
        axes[i].axis('off')
        
        # Color the title based on correctness
        if y_true[idx] == y_pred[idx]:
            axes[i].title.set_color('green')
        else:
            axes[i].title.set_color('red')
    
    plt.tight_layout()
    plt.show()

def visualize_confusion_matrix(y_true, y_pred, classes=None):
    """
    Visualize confusion matrix
    
    Parameters:
    y_true (numpy array): True labels
    y_pred (numpy array): Predicted labels
    classes (list): Class names
    """
    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes or range(10),
                yticklabels=classes or range(10))
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()

def visualize_grad_cam(model, image, layer_name=None):
    """
    Visualize Grad-CAM for model interpretability
    
    Parameters:
    model: Trained model
    image (numpy array): Input image
    layer_name (str): Name of the layer to visualize (optional)
    """
    # This is a simplified version - full implementation would require
    # TensorFlow's GradientTape or other Grad-CAM libraries
    
    # For now, we'll just show the original image
    plt.figure(figsize=(4, 4))
    if len(image.shape) == 3:
        plt.imshow(image.reshape(28, 28), cmap='gray')
    else:
        plt.imshow(image, cmap='gray')
    plt.title('Input Image')
    plt.axis('off')
    plt.show()
    
    print("Grad-CAM visualization would highlight the important regions of the image")
    print("that contributed to the model's prediction.")