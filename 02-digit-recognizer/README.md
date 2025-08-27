# 02 Building a Digit Recognizer from Scratch

## Overview

This project creates a comprehensive handwritten character recognition system that works across multiple languages and writing styles, implementing both traditional ML and deep learning approaches with performance comparison and ensemble methods.

## Dataset

- **Primary**: MNIST Dataset - http://yann.lecun.com/exdb/mnist/
- **Extended**: EMNIST for letters - https://www.nist.gov/itl/products-and-services/emnist-dataset
- **Size**: 70K digit images (28x28 grayscale)

## Novel Approach

Our implementation includes:
1. Neural Network implementation from scratch with backpropagation
2. Custom CNN architecture with batch normalization
3. Data augmentation techniques for improved generalization
4. Ensemble methods combining multiple models
5. Support for multiple languages and writing styles
6. Real-time web interface for drawing and prediction
7. Model interpretability with Grad-CAM visualizations

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

To run the interactive web interface:
```bash
streamlit run app.py
```

## Results

The CNN model achieves over 98% accuracy on the MNIST test set with real-time prediction capabilities.