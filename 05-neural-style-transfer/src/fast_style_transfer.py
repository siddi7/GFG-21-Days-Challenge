"""
Fast Neural Style Transfer Implementation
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

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        """
        Initialize residual block
        
        Parameters:
        channels (int): Number of channels
        """
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        torch.Tensor: Output tensor
        """
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = self.relu(out)
        return out

class TransformNet(nn.Module):
    def __init__(self, base_channels=32):
        """
        Initialize transformation network
        
        Parameters:
        base_channels (int): Base number of channels
        """
        super(TransformNet, self).__init__()
        
        # Downsampling layers
        self.downsample = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size=9, padding=4),
            nn.InstanceNorm2d(base_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(base_channels, base_channels*2, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels*2),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(base_channels*2, base_channels*4, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels*4),
            nn.ReLU(inplace=True)
        )
        
        # Residual blocks
        self.residual = nn.Sequential(
            ResidualBlock(base_channels*4),
            ResidualBlock(base_channels*4),
            ResidualBlock(base_channels*4),
            ResidualBlock(base_channels*4),
            ResidualBlock(base_channels*4)
        )
        
        # Upsampling layers
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(base_channels*4, base_channels*2, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(base_channels*2),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(base_channels*2, base_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(base_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(base_channels, 3, kernel_size=9, padding=4),
            nn.Tanh()
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        torch.Tensor: Output tensor
        """
        out = self.downsample(x)
        out = self.residual(out)
        out = self.upsample(out)
        return out

class FastStyleTransfer:
    def __init__(self, device=None):
        """
        Initialize fast style transfer
        
        Parameters:
        device: Computation device (CPU or GPU)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        # Initialize transformation network
        self.transform_net = TransformNet().to(self.device)
        
        # Initialize VGG feature extractor for loss computation
        self.vgg = models.vgg19(pretrained=True).features.to(self.device).eval()
        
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
    
    def get_features(self, image, layers=None):
        """
        Extract features from VGG network
        
        Parameters:
        image (torch.Tensor): Input image tensor
        layers (list): List of layer indices to extract features from
        
        Returns:
        dict: Features from selected layers
        """
        if layers is None:
            layers = [1, 6, 11, 20, 29]  # VGG19 layers for style transfer
        
        features = {}
        current = image
        
        for i, layer in enumerate(self.vgg):
            current = layer(current)
            if i in layers:
                features[i] = current
        
        return features
    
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
    
    def train(self, style_image_path, train_dataset_path, output_model_path,
              num_epochs=2, batch_size=4, learning_rate=0.001):
        """
        Train the fast style transfer model
        
        Parameters:
        style_image_path (str): Path to style image
        train_dataset_path (str): Path to training dataset directory
        output_model_path (str): Path to save trained model
        num_epochs (int): Number of training epochs
        batch_size (int): Batch size
        learning_rate (float): Learning rate
        """
        # Load style image
        style_image = self.load_image(style_image_path, max_size=256)
        
        # Extract style features and compute Gram matrices
        style_features = self.get_features(style_image)
        style_grams = {}
        for i, feature in style_features.items():
            style_grams[i] = self.gram_matrix(feature)
        
        # Define optimizer
        optimizer = optim.Adam(self.transform_net.parameters(), lr=learning_rate)
        
        # Define loss function
        mse_loss = nn.MSELoss()
        
        # Training loop
        print("Starting fast style transfer training...")
        
        for epoch in range(num_epochs):
            # In a real implementation, you would iterate through batches
            # For this demo, we'll simulate training with a few iterations
            
            for batch_idx in range(10):  # Simulate 10 batches
                # Zero gradients
                optimizer.zero_grad()
                
                # Create dummy content image (in real implementation, load from dataset)
                content_image = torch.randn(batch_size, 3, 256, 256).to(self.device)
                
                # Apply transformation network
                generated_image = self.transform_net(content_image)
                
                # Extract features from generated image
                generated_features = self.get_features(generated_image)
                
                # Extract features from content image
                content_features = self.get_features(content_image)
                
                # Compute content loss (using layer 20 - conv4_1)
                content_loss = mse_loss(generated_features[20], content_features[20])
                
                # Compute style loss
                style_loss = 0
                for i in style_grams.keys():
                    generated_gram = self.gram_matrix(generated_features[i])
                    style_loss += mse_loss(generated_gram, style_grams[i])
                
                # Compute total variation loss for smoothness
                tv_loss = torch.mean(torch.abs(generated_image[:, :, :, :-1] - generated_image[:, :, :, 1:])) + \
                         torch.mean(torch.abs(generated_image[:, :, :-1, :] - generated_image[:, :, 1:, :]))
                
                # Compute total loss
                total_loss = content_loss + style_loss * 1e5 + tv_loss * 1e-3
                
                # Backward pass
                total_loss.backward()
                
                # Update parameters
                optimizer.step()
                
                # Print progress
                if batch_idx % 5 == 0:
                    print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx}], '
                          f'Content Loss: {content_loss.item():.4f}, '
                          f'Style Loss: {style_loss.item():.4f}, '
                          f'TV Loss: {tv_loss.item():.4f}')
        
        # Save model
        torch.save(self.transform_net.state_dict(), output_model_path)
        print(f"Model saved to {output_model_path}")
    
    def stylize(self, content_image_path, model_path, output_path, 
                style_weight=1.0, content_weight=1.0):
        """
        Apply fast style transfer to content image
        
        Parameters:
        content_image_path (str): Path to content image
        model_path (str): Path to trained model
        output_path (str): Path to save output image
        style_weight (float): Weight for style
        content_weight (float): Weight for content
        
        Returns:
        PIL.Image: Stylized image
        """
        # Load trained model
        self.transform_net.load_state_dict(torch.load(model_path, map_location=self.device))
        self.transform_net.eval()
        
        # Load content image
        content_image = self.load_image(content_image_path)
        
        # Apply transformation
        with torch.no_grad():
            stylized_image = self.transform_net(content_image)
        
        # Save output
        self.save_image(stylized_image, output_path)
        print(f"Stylized image saved to {output_path}")
        
        # Return stylized image
        return self.postprocess(stylized_image.squeeze(0).cpu())

class VideoStyleTransfer(FastStyleTransfer):
    def __init__(self, device=None):
        """
        Initialize video style transfer
        
        Parameters:
        device: Computation device (CPU or GPU)
        """
        super(VideoStyleTransfer, self).__init__(device)
    
    def stylize_video(self, video_path, model_path, output_path, 
                     frame_interval=1, max_frames=None):
        """
        Apply style transfer to video
        
        Parameters:
        video_path (str): Path to input video
        model_path (str): Path to trained model
        output_path (str): Path to save output video
        frame_interval (int): Process every nth frame
        max_frames (int): Maximum number of frames to process
        """
        # Load trained model
        self.transform_net.load_state_dict(torch.load(model_path, map_location=self.device))
        self.transform_net.eval()
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        processed_frames = 0
        
        print("Starting video style transfer...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames based on interval
            if frame_count % frame_interval != 0:
                frame_count += 1
                continue
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(frame_rgb)
            
            # Preprocess image
            image_tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)
            
            # Apply transformation
            with torch.no_grad():
                stylized_tensor = self.transform_net(image_tensor)
            
            # Postprocess image
            stylized_image = self.postprocess(stylized_tensor.squeeze(0).cpu())
            
            # Convert back to OpenCV format
            stylized_cv = cv2.cvtColor(np.array(stylized_image), cv2.COLOR_RGB2BGR)
            
            # Write frame
            out.write(stylized_cv)
            
            processed_frames += 1
            frame_count += 1
            
            # Print progress
            if processed_frames % 10 == 0:
                print(f"Processed {processed_frames} frames")
            
            # Stop if max_frames reached
            if max_frames and processed_frames >= max_frames:
                break
        
        # Release resources
        cap.release()
        out.release()
        
        print(f"Video style transfer completed. Output saved to {output_path}")