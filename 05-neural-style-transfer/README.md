# 05 Generating Art with Neural Style Transfer

## Overview

This project develops an advanced neural style transfer system that can blend multiple artistic styles, preserve content semantics, and allow fine-grained style control through user-interactive parameters while maintaining high-resolution output quality.

## Dataset

- **Primary**: WikiArt Dataset - https://www.kaggle.com/c/painter-by-numbers
- **Style Images**: Famous artwork collections
- **Content Images**: High-resolution photography dataset
- **Size**: 250K+ artworks across different styles and periods

## Novel Approach

Our implementation includes:
1. VGG-based feature extraction for content and style representation
2. Advanced loss functions (content, style, and total variation loss)
3. Multi-style transfer with adaptive instance normalization
4. High-resolution processing with progressive growing techniques
5. Interactive control with style strength and content preservation sliders
6. Real-time processing with fast neural style transfer
7. Video style transfer and batch processing capabilities

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

To apply style transfer between specific images:
```bash
python main.py --content_image content.jpg --style_image style.jpg --output_image output.jpg
```

To apply multiple styles:
```bash
python main.py --content_image content.jpg --style_images style1.jpg,style2.jpg --weights 0.6,0.4
```

## Results

The system can generate high-quality artistic images with multiple style blending in under 10 seconds on GPU.