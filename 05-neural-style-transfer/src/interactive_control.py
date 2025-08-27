"""
Interactive Control Module for Neural Style Transfer
"""
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2

class StyleController:
    def __init__(self, style_transfer_model):
        """
        Initialize style controller
        
        Parameters:
        style_transfer_model: Style transfer model instance
        """
        self.model = style_transfer_model
        self.style_strength = 1.0
        self.content_preservation = 1.0
        self.color_preservation = False
    
    def set_style_strength(self, strength):
        """
        Set style strength parameter
        
        Parameters:
        strength (float): Style strength (0.0 to 1.0)
        """
        self.style_strength = max(0.0, min(1.0, strength))
        print(f"Style strength set to {self.style_strength}")
    
    def set_content_preservation(self, preservation):
        """
        Set content preservation parameter
        
        Parameters:
        preservation (float): Content preservation (0.0 to 1.0)
        """
        self.content_preservation = max(0.0, min(1.0, preservation))
        print(f"Content preservation set to {self.content_preservation}")
    
    def set_color_preservation(self, preserve):
        """
        Set color preservation flag
        
        Parameters:
        preserve (bool): Whether to preserve original colors
        """
        self.color_preservation = preserve
        print(f"Color preservation set to {self.color_preservation}")
    
    def apply_style_with_controls(self, content_image, style_image, output_path=None):
        """
        Apply style transfer with interactive controls
        
        Parameters:
        content_image: Content image (path or tensor)
        style_image: Style image (path or tensor)
        output_path (str): Output image path
        
        Returns:
        torch.Tensor: Generated image tensor
        """
        # Adjust loss weights based on controls
        content_weight = 1e5 * self.content_preservation
        style_weight = 1e10 * self.style_strength
        tv_weight = 1e-3
        
        # Apply style transfer
        result = self.model.transfer_style(
            content_image, style_image, output_path,
            content_weight=content_weight,
            style_weight=style_weight,
            tv_weight=tv_weight
        )
        
        # Apply color preservation if requested
        if self.color_preservation:
            result = self._preserve_colors(content_image, result)
        
        return result
    
    def _preserve_colors(self, content_image, stylized_image):
        """
        Preserve original colors in stylized image
        
        Parameters:
        content_image: Original content image
        stylized_image: Stylized image
        
        Returns:
        torch.Tensor: Color-preserved image
        """
        # Convert tensors to numpy arrays
        if torch.is_tensor(content_image):
            content_np = content_image.squeeze(0).cpu().numpy()
        else:
            content_np = content_image
        
        if torch.is_tensor(stylized_image):
            stylized_np = stylized_image.squeeze(0).cpu().numpy()
        else:
            stylized_np = stylized_image
        
        # Convert to LAB color space
        content_lab = self._rgb_to_lab(content_np.transpose(1, 2, 0))
        stylized_lab = self._rgb_to_lab(stylized_np.transpose(1, 2, 0))
        
        # Replace luminance channel of stylized image with content luminance
        result_lab = stylized_lab.copy()
        result_lab[:, :, 0] = content_lab[:, :, 0]
        
        # Convert back to RGB
        result_rgb = self._lab_to_rgb(result_lab)
        
        # Convert back to tensor
        result_tensor = torch.from_numpy(result_rgb.transpose(2, 0, 1)).float().unsqueeze(0)
        
        return result_tensor
    
    def _rgb_to_lab(self, rgb):
        """
        Convert RGB to LAB color space
        
        Parameters:
        rgb (numpy array): RGB image
        
        Returns:
        numpy array: LAB image
        """
        # Normalize RGB to [0, 1]
        rgb_norm = rgb.astype(np.float32) / 255.0 if rgb.max() > 1 else rgb.astype(np.float32)
        
        # Convert to LAB using OpenCV
        lab = cv2.cvtColor(rgb_norm, cv2.COLOR_RGB2LAB)
        return lab
    
    def _lab_to_rgb(self, lab):
        """
        Convert LAB to RGB color space
        
        Parameters:
        lab (numpy array): LAB image
        
        Returns:
        numpy array: RGB image
        """
        # Convert to RGB using OpenCV
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # Denormalize to [0, 255] if needed
        if rgb.max() <= 1:
            rgb = (rgb * 255).astype(np.uint8)
        
        return rgb

class InteractiveVisualizer:
    def __init__(self):
        """Initialize interactive visualizer"""
        self.fig = None
        self.ax = None
    
    def visualize_transfer_process(self, content_image, style_image, 
                                 intermediate_results, save_path=None):
        """
        Visualize the style transfer process
        
        Parameters:
        content_image: Content image
        style_image: Style image
        intermediate_results (list): List of intermediate results
        save_path (str): Path to save visualization
        """
        # Create figure
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Neural Style Transfer Process', fontsize=16)
        
        # Display content image
        axes[0, 0].imshow(self._tensor_to_image(content_image))
        axes[0, 0].set_title('Content Image')
        axes[0, 0].axis('off')
        
        # Display style image
        axes[0, 1].imshow(self._tensor_to_image(style_image))
        axes[0, 1].set_title('Style Image')
        axes[0, 1].axis('off')
        
        # Display intermediate results
        for i, result in enumerate(intermediate_results[:4]):
            row = (i // 2) + 1
            col = i % 2
            if row < 2:
                axes[row, col].imshow(self._tensor_to_image(result))
                axes[row, col].set_title(f'Intermediate Result {i+1}')
                axes[row, col].axis('off')
        
        # Display final result
        if len(intermediate_results) > 0:
            axes[1, 2].imshow(self._tensor_to_image(intermediate_results[-1]))
            axes[1, 2].set_title('Final Result')
            axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        # Save if path provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()
    
    def _tensor_to_image(self, tensor):
        """
        Convert tensor to displayable image
        
        Parameters:
        tensor: Image tensor
        
        Returns:
        numpy array: Displayable image
        """
        if torch.is_tensor(tensor):
            # Convert tensor to numpy
            if tensor.dim() == 4:
                image = tensor.squeeze(0).cpu().numpy()
            else:
                image = tensor.cpu().numpy()
            
            # Transpose from CHW to HWC
            image = image.transpose(1, 2, 0)
            
            # Denormalize if needed
            if image.min() < 0 or image.max() > 1:
                image = (image - image.min()) / (image.max() - image.min())
        else:
            image = tensor
        
        return image
    
    def plot_loss_curves(self, content_losses, style_losses, tv_losses, save_path=None):
        """
        Plot loss curves during training
        
        Parameters:
        content_losses (list): Content loss values
        style_losses (list): Style loss values
        tv_losses (list): Total variation loss values
        save_path (str): Path to save plot
        """
        plt.figure(figsize=(12, 4))
        
        # Plot content loss
        plt.subplot(1, 3, 1)
        plt.plot(content_losses)
        plt.title('Content Loss')
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.grid(True)
        
        # Plot style loss
        plt.subplot(1, 3, 2)
        plt.plot(style_losses)
        plt.title('Style Loss')
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.grid(True)
        
        # Plot total variation loss
        plt.subplot(1, 3, 3)
        plt.plot(tv_losses)
        plt.title('Total Variation Loss')
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.grid(True)
        
        plt.tight_layout()
        
        # Save if path provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Loss curves saved to {save_path}")
        
        plt.show()

class BatchProcessor:
    def __init__(self, style_transfer_model):
        """
        Initialize batch processor
        
        Parameters:
        style_transfer_model: Style transfer model instance
        """
        self.model = style_transfer_model
    
    def process_batch(self, content_paths, style_paths, output_dir, 
                     style_weights=None, **kwargs):
        """
        Process a batch of images
        
        Parameters:
        content_paths (list): List of content image paths
        style_paths (list): List of style image paths
        output_dir (str): Output directory
        style_weights (list): List of style weights
        **kwargs: Additional arguments for style transfer
        """
        import os
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Process each content-style pair
        for i, content_path in enumerate(content_paths):
            for j, style_path in enumerate(style_paths):
                # Generate output path
                content_name = os.path.splitext(os.path.basename(content_path))[0]
                style_name = os.path.splitext(os.path.basename(style_path))[0]
                output_path = os.path.join(
                    output_dir, 
                    f"{content_name}_styled_with_{style_name}.jpg"
                )
                
                # Apply style transfer
                print(f"Processing {content_path} with {style_path}...")
                
                try:
                    if len(style_paths) == 1:
                        # Single style transfer
                        self.model.transfer_style(
                            content_path, style_path, output_path, **kwargs
                        )
                    else:
                        # Multi-style transfer if multiple styles
                        self.model.transfer_multiple_styles(
                            content_path, style_paths, style_weights, output_path, **kwargs
                        )
                    
                    print(f"Saved result to {output_path}")
                except Exception as e:
                    print(f"Error processing {content_path} with {style_path}: {e}")
        
        print(f"Batch processing completed. Results saved to {output_dir}")