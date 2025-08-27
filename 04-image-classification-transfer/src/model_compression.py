"""
Model Compression Module for Fast Image Classification
"""
import torch
import torch.nn as nn
import numpy as np

class ModelPruner:
    def __init__(self, model):
        """
        Initialize model pruner
        
        Parameters:
        model: PyTorch model to prune
        """
        self.model = model
    
    def prune_weights(self, pruning_ratio=0.2):
        """
        Apply magnitude-based pruning to model weights
        
        Parameters:
        pruning_ratio (float): Ratio of weights to prune (0.0 to 1.0)
        """
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                # Get weights
                weight = module.weight.data
                
                # Calculate threshold
                threshold = torch.quantile(torch.abs(weight), pruning_ratio)
                
                # Create mask
                mask = torch.abs(weight) > threshold
                
                # Apply mask
                weight *= mask
                
                # Update weights
                module.weight.data = weight
                
                print(f"Pruned {name}: {torch.sum(mask == 0).item()} / {mask.numel()} weights")
    
    def prune_filters(self, pruning_ratio=0.2):
        """
        Apply filter-level pruning to convolutional layers
        
        Parameters:
        pruning_ratio (float): Ratio of filters to prune (0.0 to 1.0)
        """
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                # Calculate L2 norm for each filter
                filter_norms = torch.norm(module.weight.data, p=2, dim=(1, 2, 3))
                
                # Calculate threshold
                threshold = torch.quantile(filter_norms, pruning_ratio)
                
                # Create mask
                mask = filter_norms > threshold
                
                # Apply mask to weights
                module.weight.data *= mask.view(-1, 1, 1, 1)
                
                # Apply mask to biases if they exist
                if module.bias is not None:
                    module.bias.data *= mask
                
                print(f"Pruned filters in {name}: {torch.sum(mask == 0).item()} / {mask.numel()} filters")

class ModelQuantizer:
    def __init__(self, model):
        """
        Initialize model quantizer
        
        Parameters:
        model: PyTorch model to quantize
        """
        self.model = model
    
    def quantize_dynamic(self):
        """
        Apply dynamic quantization to the model
        
        Returns:
        torch.nn.Module: Quantized model
        """
        try:
            # Apply dynamic quantization
            quantized_model = torch.quantization.quantize_dynamic(
                self.model,
                {nn.Linear, nn.Conv2d},
                dtype=torch.qint8
            )
            
            print("Dynamic quantization completed successfully.")
            return quantized_model
        except Exception as e:
            print(f"Error during dynamic quantization: {e}")
            return self.model
    
    def quantize_static(self, calibration_data):
        """
        Apply static quantization to the model
        
        Parameters:
        calibration_data: Data for calibration
        
        Returns:
        torch.nn.Module: Quantized model
        """
        try:
            # Prepare model for static quantization
            self.model.eval()
            self.model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
            torch.quantization.prepare(self.model, inplace=True)
            
            # Calibrate with sample data
            with torch.no_grad():
                for data in calibration_data:
                    self.model(data)
            
            # Convert to quantized model
            torch.quantization.convert(self.model, inplace=True)
            
            print("Static quantization completed successfully.")
            return self.model
        except Exception as e:
            print(f"Error during static quantization: {e}")
            return self.model

class ModelDistiller:
    def __init__(self, teacher_model, student_model):
        """
        Initialize model distiller
        
        Parameters:
        teacher_model: Pre-trained teacher model
        student_model: Smaller student model to train
        """
        self.teacher_model = teacher_model
        self.student_model = student_model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def distill(self, train_loader, epochs=10, temperature=3.0, alpha=0.7):
        """
        Perform knowledge distillation
        
        Parameters:
        train_loader: Training data loader
        epochs (int): Number of training epochs
        temperature (float): Temperature for softening probabilities
        alpha (float): Weight for combining soft targets and hard targets
        """
        # Move models to device
        self.teacher_model = self.teacher_model.to(self.device)
        self.student_model = self.student_model.to(self.device)
        
        # Set teacher to evaluation mode
        self.teacher_model.eval()
        
        # Set student to training mode
        self.student_model.train()
        
        # Define optimizer for student model
        optimizer = torch.optim.Adam(self.student_model.parameters(), lr=0.001)
        
        # Define loss function
        criterion = nn.KLDivLoss(reduction='batchmean')
        ce_loss = nn.CrossEntropyLoss()
        
        print("Starting knowledge distillation...")
        
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            total = 0
            
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                # Zero gradients
                optimizer.zero_grad()
                
                # Forward pass through student
                student_output = self.student_model(data)
                
                # Forward pass through teacher (no gradient)
                with torch.no_grad():
                    teacher_output = self.teacher_model(data)
                
                # Soften probabilities
                soft_teacher = torch.softmax(teacher_output / temperature, dim=1)
                soft_student = torch.log_softmax(student_output / temperature, dim=1)
                
                # Compute distillation loss
                distill_loss = criterion(soft_student, soft_teacher) * (temperature ** 2)
                
                # Compute classification loss
                class_loss = ce_loss(student_output, target)
                
                # Combine losses
                loss = alpha * distill_loss + (1 - alpha) * class_loss
                
                # Backward pass
                loss.backward()
                
                # Update weights
                optimizer.step()
                
                # Statistics
                total_loss += loss.item()
                _, predicted = student_output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
                
                # Print progress
                if batch_idx % 100 == 0:
                    print(f'Epoch: {epoch+1}/{epochs}, Batch: {batch_idx}, '
                          f'Loss: {loss.item():.4f}, '
                          f'Accuracy: {100.*correct/total:.2f}%')
            
            # Print epoch statistics
            avg_loss = total_loss / len(train_loader)
            accuracy = 100. * correct / total
            print(f'Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}, '
                  f'Accuracy: {accuracy:.2f}%')
        
        print("Knowledge distillation completed.")

def compare_model_sizes(original_model, compressed_model):
    """
    Compare sizes of original and compressed models
    
    Parameters:
    original_model: Original PyTorch model
    compressed_model: Compressed PyTorch model
    
    Returns:
    dict: Size comparison metrics
    """
    # Calculate original model size
    original_params = sum(p.numel() for p in original_model.parameters())
    original_trainable_params = sum(p.numel() for p in original_model.parameters() if p.requires_grad)
    
    # Calculate compressed model size
    compressed_params = sum(p.numel() for p in compressed_model.parameters())
    compressed_trainable_params = sum(p.numel() for p in compressed_model.parameters() if p.requires_grad)
    
    # Calculate compression ratio
    param_compression_ratio = compressed_params / original_params
    size_reduction = (1 - param_compression_ratio) * 100
    
    return {
        'original_params': original_params,
        'original_trainable_params': original_trainable_params,
        'compressed_params': compressed_params,
        'compressed_trainable_params': compressed_trainable_params,
        'compression_ratio': param_compression_ratio,
        'size_reduction_percent': size_reduction
    }