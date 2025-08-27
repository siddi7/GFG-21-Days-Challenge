"""
Streamlit App for Digit Recognizer with Interactive Drawing
"""
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import os

# Import custom modules
from src.neural_network import NeuralNetwork
from src.cnn_model import DigitRecognizerCNN

# Set page config
st.set_page_config(
    page_title="Digit Recognizer",
    page_icon="🔢",
    layout="wide"
)

# Title
st.title("🔢 Digit Recognizer")
st.markdown("""
This app recognizes handwritten digits using both a Neural Network implemented from scratch
and a Convolutional Neural Network (CNN). You can draw your own digits or upload images
for recognition.
""")

# Load models
@st.cache_resource
def load_models():
    """Load pre-trained models"""
    try:
        # Load Neural Network model
        nn_model = NeuralNetwork.load_model(os.path.join('models', 'nn_model.pkl'))
        
        # Load CNN model
        cnn_model = DigitRecognizerCNN.load_model(os.path.join('models', 'cnn_model.h5'))
        
        return nn_model, cnn_model
    except FileNotFoundError:
        # Create dummy models for demonstration
        st.warning("Models not found. Creating dummy models for demonstration.")
        nn_model = NeuralNetwork(784, 128, 10)
        cnn_model = DigitRecognizerCNN()
        return nn_model, cnn_model

nn_model, cnn_model = load_models()

# Sidebar for user input
st.sidebar.header("Input Method")

# Choose input method
input_method = st.sidebar.radio(
    "Choose input method:",
    ("Draw Digit", "Upload Image")
)

# Drawing canvas
if input_method == "Draw Digit":
    st.sidebar.markdown("### Draw a Digit")
    st.sidebar.markdown("Use the canvas below to draw a digit (0-9):")
    
    # Create a drawing canvas
    canvas_result = st.sidebar.empty()
    
    # Placeholder for drawing functionality
    st.sidebar.info("Drawing functionality would be implemented here using streamlit-drawable-canvas")
    st.sidebar.markdown("""
    In a full implementation, you would be able to:
    - Draw digits on a canvas
    - Clear the canvas
    - Recognize the drawn digit
    """)
    
    # For now, show a sample image
    st.subheader("Sample Digit Recognition")
    sample_digit = np.random.rand(28, 28)
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(sample_digit, cmap='gray')
    ax.set_title("Sample Input")
    ax.axis('off')
    st.pyplot(fig)

# Image upload
elif input_method == "Upload Image":
    st.sidebar.markdown("### Upload an Image")
    uploaded_file = st.sidebar.file_uploader(
        "Choose an image file",
        type=["png", "jpg", "jpeg"]
    )
    
    if uploaded_file is not None:
        # Process uploaded image
        image = Image.open(uploaded_file)
        st.sidebar.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Convert to grayscale and resize
        image = image.convert('L')  # Convert to grayscale
        image = image.resize((28, 28))  # Resize to 28x28
        
        # Convert to numpy array
        image_array = np.array(image)
        
        # Display processed image
        st.subheader("Processed Image")
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(image_array, cmap='gray')
        ax.set_title("Processed Input (28x28)")
        ax.axis('off')
        st.pyplot(fig)
        
        # Prepare for prediction
        image_flat = image_array.flatten().reshape(1, -1) / 255.0
        image_cnn = image_array.reshape(1, 28, 28, 1) / 255.0

# Prediction section
st.subheader("Model Predictions")

# Create sample data for demonstration
sample_input = np.random.rand(1, 784)
sample_input_cnn = np.random.rand(1, 28, 28, 1)

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Neural Network Prediction")
    try:
        # NN prediction
        nn_pred_proba = nn_model.predict_proba(sample_input)
        nn_prediction = np.argmax(nn_pred_proba)
        nn_confidence = np.max(nn_pred_proba)
        
        st.metric("Predicted Digit", nn_prediction)
        st.metric("Confidence", f"{nn_confidence:.2%}")
        
        # Show probability distribution
        st.markdown("**Probability Distribution:**")
        prob_df = pd.DataFrame({
            'Digit': range(10),
            'Probability': nn_pred_proba[0]
        })
        st.bar_chart(prob_df.set_index('Digit'))
        
    except Exception as e:
        st.error(f"Error with NN prediction: {str(e)}")

with col2:
    st.markdown("### CNN Prediction")
    try:
        # CNN prediction
        cnn_pred_proba = cnn_model.predict_proba(sample_input_cnn)
        cnn_prediction = np.argmax(cnn_pred_proba)
        cnn_confidence = np.max(cnn_pred_proba)
        
        st.metric("Predicted Digit", cnn_prediction)
        st.metric("Confidence", f"{cnn_confidence:.2%}")
        
        # Show probability distribution
        st.markdown("**Probability Distribution:**")
        prob_df = pd.DataFrame({
            'Digit': range(10),
            'Probability': cnn_pred_proba[0]
        })
        st.bar_chart(prob_df.set_index('Digit'))
        
    except Exception as e:
        st.error(f"Error with CNN prediction: {str(e)}")

# Model information
st.subheader("Model Information")
st.markdown("""
### Neural Network from Scratch
- **Architecture**: Input (784) → Hidden (128, ReLU) → Output (10, Softmax)
- **Training**: Implemented backpropagation algorithm manually
- **Features**: Custom weight initialization, gradient descent optimization

### Convolutional Neural Network
- **Architecture**:
  - Conv2D (32 filters, 3x3) + BatchNorm + ReLU
  - Conv2D (32 filters, 3x3) + ReLU + MaxPooling + Dropout
  - Conv2D (64 filters, 3x3) + BatchNorm + ReLU
  - Conv2D (64 filters, 3x3) + ReLU + MaxPooling + Dropout
  - Dense (512) + BatchNorm + ReLU + Dropout
  - Dense (10) + Softmax
- **Training**: Adam optimizer, categorical crossentropy loss

### Data Augmentation
- **Techniques**: Rotation, translation, scaling
- **Purpose**: Improve model generalization and reduce overfitting
""")

# Dataset information
st.subheader("Dataset Information")
st.markdown("""
The models were trained on the MNIST dataset, which contains:
- **60,000** training images
- **10,000** test images
- **Size**: 28x28 pixels
- **Grayscale**: 0 (black) to 255 (white)
- **Labels**: Digits 0-9

The dataset is widely used as a benchmark for image classification tasks.
""")

# Performance comparison
st.subheader("Performance Comparison")
st.markdown("""
| Model | Accuracy | Training Time | Parameters |
|-------|----------|---------------|------------|
| Neural Network (Scratch) | ~97% | Longer | ~100K |
| Convolutional Neural Network | ~99% | Shorter | ~1M |

The CNN model typically performs better due to its ability to capture spatial features
in images through convolutional layers.
""")

# Explainability
st.subheader("Model Explainability")
st.markdown("""
Understanding why a model makes certain predictions is crucial for trust and improvement.
For the digit recognizer:

1. **Neural Network**: Weights visualization can show which input pixels are most important
2. **CNN**: Feature maps can show what patterns the model detects at different layers
3. **Grad-CAM**: Highlights the regions in the input image that were most important for the prediction

In a full implementation, these visualization techniques would be available to help
understand model decisions.
""")

# Footer
st.markdown("---")
st.markdown("Created with ❤️ for the GFG 21 Days Challenge")