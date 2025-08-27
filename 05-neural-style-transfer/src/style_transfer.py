"""
Neural Style Transfer Implementation
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
import os

class VGGFeatureExtractor(nn.Module):
    def __init__(self, layers=None):
        """
        Initialize VGG feature extractor for style transfer
        
        Parameters:
        layers (dict): Dictionary mapping layer names to indices
        """
        super(VGGFeatureExtractor, self).__init__()
        
        # Load pre-trained VGG19 model
        vgg = models.vgg19(pretrained=True).features
        
        # Define layers to extract features from
        if layers is None:
            self.layers = {
                '0': 'conv1_1',
                '5': 'conv2_1', 
                '10': 'conv3_1',
                '19': 'conv4_1',
                '28': 'conv5_1'
            }
        else:
            self.layers = layers
        
        # Extract relevant layers
        self.features = nn.ModuleList()
        self.layer_names = []
        
        for i, layer in enumerate(vgg):
            if str(i) in self.layers:
                self.features.append(layer)
                self.layer_names.append(self.layers[str(i)])
            else:
                self.features.append(layer)
    
    def forward(self, x):
        """
        Forward pass to extract features
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        dict: Features from selected layers
        """
        features = {}
        current = x
        
        for i, layer in enumerate(self.features):
            current = layer(current)
            if i < len(self.layer_names):
                features[self.layer_names[i]] = current
        
        return features

class StyleTransfer:
    def __init__(self, device=None):
        """
        Initialize style transfer
        
        Parameters:
        device: Computation device (CPU or GPU)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        # Initialize VGG feature extractor
        self.feature_extractor = VGGFeatureExtractor()
        self.feature_extractor.to(self.device).eval()
        
        # Image preprocessing
        self.preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Image postprocessing
        self.postprocess = transforms.Compose([
            transforms.Normalize(mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225], 
                               std=[1/0.229, 1/0.224, 1/0.225]),
            transforms.ToPILImage()
        ])
    
    def load_image(self, image_path, max_size=512):
        """
        Load and preprocess image
        
        Parameters:
        image_path (str): Path to image file
        max_size (int): Maximum dimension for resizing
        
        Returns:
        torch.Tensor: Preprocessed image tensor
        """
        image = Image.open(image_path).convert('RGB')
        
        # Resize image while maintaining aspect ratio
        if max(image.size) > max_size:
            ratio = max_size / max(image.size)
            new_size = tuple([int(x * ratio) for x in image.size])
            image = image.resize(new_size, Image.LANCZOS)
        
        # Convert to tensor
        image_tensor = self.preprocess(image).unsqueeze(0)
        return image_tensor.to(self.device)
    
    def save_image(self, tensor, output_path):
        """
        Save tensor as image
        
        Parameters:
        tensor (torch.Tensor): Image tensor
        output_path (str): Output path
        """
        # Convert to PIL image
        image = self.postprocess(tensor.squeeze(0).cpu())
        image.save(output_path)
    
    def gram_matrix(self, feature):
        """
        Compute Gram matrix for style representation
        
        Parameters:
        feature (torch.Tensor): Feature tensor of shape (C, H, W)
        
        Returns:
        torch.Tensor: Gram matrix of shape (C, C)
        """
        (c, h, w) = feature.size()
        feature = feature.view(c, h * w)
        gram = torch.mm(feature, feature.t())
        return gram.div(c * h * w)
    
    def content_loss(self, content_features, generated_features):
        """
        Compute content loss
        
        Parameters:
        content_features (torch.Tensor): Content features
        generated_features (torch.Tensor): Generated features
        
        Returns:
        torch.Tensor: Content loss
        """
        return torch.mean((content_features - generated_features) ** 2)
    
    def style_loss(self, style_gram, generated_features):
        """
        Compute style loss
        
        Parameters:
        style_gram (torch.Tensor): Style Gram matrix
        generated_features (torch.Tensor): Generated features
        
        Returns:
        torch.Tensor: Style loss
        """
        generated_gram = self.gram_matrix(generated_features)
        return torch.mean((style_gram - generated_gram) ** 2)
    
    def total_variation_loss(self, img):
        """
        Compute total variation loss for smoothness
        
        Parameters:
        img (torch.Tensor): Image tensor
        
        Returns:
        torch.Tensor: Total variation loss
        """
        loss = torch.mean(torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:])) + \
               torch.mean(torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]))
        return loss
    
    def transfer_style(self, content_image, style_image, output_path=None,
                      content_weight=1e5, style_weight=1e10, tv_weight=1e-3,
                      num_steps=300, learning_rate=0.01):
        """
        Perform neural style transfer
        
        Parameters:
        content_image (str or torch.Tensor): Content image path or tensor
        style_image (str or torch.Tensor): Style image path or tensor
        output_path (str): Output image path
        content_weight (float): Weight for content loss
        style_weight (float): Weight for style loss
        tv_weight (float): Weight for total variation loss
        num_steps (int): Number of optimization steps
        learning_rate (float): Learning rate for optimizer
        
        Returns:
        torch.Tensor: Generated image tensor
        """
        # Load images
        if isinstance(content_image, str):
            content_tensor = self.load_image(content_image)
        else:
            content_tensor = content_image.to(self.device)
        
        if isinstance(style_image, str):
            style_tensor = self.load_image(style_image)
        else:
            style_tensor = style_image.to(self.device)
        
        # Extract content features
        with torch.no_grad():
            content_features = self.feature_extractor(content_tensor)
            content_target = content_features['conv4_1']
        
        # Extract style features and compute Gram matrices
        with torch.no_grad():
            style_features = self.feature_extractor(style_tensor)
            style_grams = {}
            for name, feature in style_features.items():
                style_grams[name] = self.gram_matrix(feature)
        
        # Initialize generated image as content image with noise
        generated_tensor = content_tensor.clone().requires_grad_(True)
        
        # Define optimizer
        optimizer = optim.Adam([generated_tensor], lr=learning_rate)
        
        print("Starting style transfer...")
        
        for step in range(num_steps):
            # Zero gradients
            optimizer.zero_grad()
            
            # Extract features from generated image
            generated_features = self.feature_extractor(generated_tensor)
            
            # Compute content loss
            content_loss = self.content_loss(content_target, 
                                           generated_features['conv4_1'])
            
            # Compute style loss
            style_loss = 0
            for name in style_grams.keys():
                style_loss += self.style_loss(style_grams[name], 
                                            generated_features[name])
            
            # Compute total variation loss
            tv_loss = self.total_variation_loss(generated_tensor)
            
            # Compute total loss
            total_loss = content_weight * content_loss + \
                        style_weight * style_loss + \
                        tv_weight * tv_loss
            
            # Backward pass
            total_loss.backward()
            
            # Update parameters
            optimizer.step()
            
            # Print progress
            if step % 50 == 0:
                print(f'Step [{step}/{num_steps}], '
                      f'Content Loss: {content_loss.item():.4f}, '
                      f'Style Loss: {style_loss.item():.4f}, '
                      f'TV Loss: {tv_loss.item():.4f}')
        
        # Post-process generated image
        generated_tensor.data.clamp_(0, 1)
        
        # Save output if path provided
        if output_path:
            self.save_image(generated_tensor, output_path)
            print(f"Output saved to {output_path}")
        
        return generated_tensor

class MultiStyleTransfer(StyleTransfer):
    def __init__(self, device=None):
        """
        Initialize multi-style transfer
        
        Parameters:
        device: Computation device (CPU or GPU)
        """
        super(MultiStyleTransfer, self).__init__(device)
    
    def transfer_multiple_styles(self, content_image, style_images, style_weights=None,
                               output_path=None, **kwargs):
        """
        Transfer multiple styles to content image
        
        Parameters:
        content_image (str or torch.Tensor): Content image
        style_images (list): List of style image paths or tensors
        style_weights (list): List of weights for each style (default: equal weights)
        output_path (str): Output image path
        **kwargs: Additional arguments for transfer_style
        
        Returns:
        torch.Tensor: Generated image tensor
        """
        # Validate style weights
        if style_weights is None:
            style_weights = [1.0 / len(style_images)] * len(style_images)
        
        if len(style_weights) != len(style_images):
            raise ValueError("Number of style weights must match number of style images")
        
        # Normalize weights
        total_weight = sum(style_weights)
        style_weights = [w / total_weight for w in style_weights]
        
        # Load content image
        if isinstance(content_image, str):
            content_tensor = self.load_image(content_image)
        else:
            content_tensor = content_image.to(self.device)
        
        # Extract content features
        with torch.no_grad():
            content_features = self.feature_extractor(content_tensor)
            content_target = content_features['conv4_1']
        
        # Extract style features and compute weighted Gram matrices
        style_grams = {}
        for i, style_img in enumerate(style_images):
            # Load style image
            if isinstance(style_img, str):
                style_tensor = self.load_image(style_img)
            else:
                style_tensor = style_img.to(self.device)
            
            # Extract style features
            with torch.no_grad():
                style_features = self.feature_extractor(style_tensor)
            
            # Compute weighted Gram matrices
            for name, feature in style_features.items():
                gram = self.gram_matrix(feature)
                if name not in style_grams:
                    style_grams[name] = style_weights[i] * gram
                else:
                    style_grams[name] += style_weights[i] * gram
        
        # Initialize generated image
        generated_tensor = content_tensor.clone().requires_grad_(True)
        
        # Define optimizer
        optimizer = optim.Adam([generated_tensor], lr=kwargs.get('learning_rate', 0.01))
        
        # Get loss weights
        content_weight = kwargs.get('content_weight', 1e5)
        style_weight = kwargs.get('style_weight', 1e10)
        tv_weight = kwargs.get('tv_weight', 1e-3)
        num_steps = kwargs.get('num_steps', 300)
        
        print("Starting multi-style transfer...")
        
        for step in range(num_steps):
            # Zero gradients
            optimizer.zero_grad()
            
            # Extract features from generated image
            generated_features = self.feature_extractor(generated_tensor)
            
            # Compute content loss
            content_loss = self.content_loss(content_target, 
                                           generated_features['conv4_1'])
            
            # Compute style loss
            style_loss = 0
            for name in style_grams.keys():
                generated_gram = self.gram_matrix(generated_features[name])
                style_loss += torch.mean((style_grams[name] - generated_gram) ** 2)
            
            # Compute total variation loss
            tv_loss = self.total_variation_loss(generated_tensor)
            
            # Compute total loss
            total_loss = content_weight * content_loss + \
                        style_weight * style_loss + \
                        tv_weight * tv_loss
            
            # Backward pass
            total_loss.backward()
            
            # Update parameters
            optimizer.step()
            
            # Print progress
            if step % 50 == 0:
                print(f'Step [{step}/{num_steps}], '
                      f'Content Loss: {content_loss.item():.4f}, '
                      f'Style Loss: {style_loss.item():.4f}, '
                      f'TV Loss: {tv_loss.item():.4f}')
        
        # Post-process generated image
        generated_tensor.data.clamp_(0, 1)
        
        # Save output if path provided
        if output_path:
            self.save_image(generated_tensor, output_path)
            print(f"Output saved to {output_path}")
        
        return generated_tensor