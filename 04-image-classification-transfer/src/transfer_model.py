"""
Transfer Learning Model Implementation for Fast Image Classification
"""
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau
import torch.nn.functional as F

class TransferLearningModel:
    def __init__(self, model_name='resnet50', num_classes=10, pretrained=True):
        """
        Initialize transfer learning model
        
        Parameters:
        model_name (str): Name of the pre-trained model
        num_classes (int): Number of output classes
        pretrained (bool): Whether to use pre-trained weights
        """
        self.model_name = model_name
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the pre-trained model"""
        if self.model_name == 'resnet50':
            self.model = models.resnet50(pretrained=self.pretrained)
            # Replace the final layer
            num_features = self.model.fc.in_features
            self.model.fc = nn.Linear(num_features, self.num_classes)
            
        elif self.model_name == 'resnet101':
            self.model = models.resnet101(pretrained=self.pretrained)
            # Replace the final layer
            num_features = self.model.fc.in_features
            self.model.fc = nn.Linear(num_features, self.num_classes)
            
        elif self.model_name == 'efficientnet_b0':
            self.model = models.efficientnet_b0(pretrained=self.pretrained)
            # Replace the final layer
            num_features = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Linear(num_features, self.num_classes)
            
        elif self.model_name == 'mobilenet_v2':
            self.model = models.mobilenet_v2(pretrained=self.pretrained)
            # Replace the final layer
            num_features = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Linear(num_features, self.num_classes)
            
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")
        
        # Move model to device
        self.model = self.model.to(self.device)
    
    def freeze_backbone(self):
        """Freeze the backbone layers"""
        # Freeze all layers except the final classifier
        for param in self.model.parameters():
            param.requires_grad = False
            
        # Unfreeze the final classifier
        if self.model_name in ['resnet50', 'resnet101']:
            for param in self.model.fc.parameters():
                param.requires_grad = True
        elif self.model_name in ['efficientnet_b0', 'mobilenet_v2']:
            for param in self.model.classifier.parameters():
                param.requires_grad = True
    
    def unfreeze_backbone(self, fraction=1.0):
        """
        Unfreeze backbone layers
        
        Parameters:
        fraction (float): Fraction of layers to unfreeze (0.0 to 1.0)
        """
        # Unfreeze all parameters
        for param in self.model.parameters():
            param.requires_grad = True
            
        # If fraction < 1.0, freeze some layers
        if fraction < 1.0:
            # Get all parameters
            params = list(self.model.parameters())
            num_params = len(params)
            num_to_freeze = int(num_params * (1.0 - fraction))
            
            # Freeze the first num_to_freeze parameters
            for i in range(num_to_freeze):
                params[i].requires_grad = False
    
    def get_optimizer(self, learning_rate=0.001, optimizer_type='adam', 
                      backbone_lr_factor=0.1):
        """
        Get optimizer with different learning rates for backbone and classifier
        
        Parameters:
        learning_rate (float): Learning rate for classifier
        optimizer_type (str): Type of optimizer ('adam' or 'sgd')
        backbone_lr_factor (float): Factor to reduce learning rate for backbone
        
        Returns:
        torch.optim.Optimizer: Configured optimizer
        """
        # Separate parameters for backbone and classifier
        backbone_params = []
        classifier_params = []
        
        # Identify backbone and classifier parameters
        if self.model_name in ['resnet50', 'resnet101']:
            # For ResNet, everything except fc is backbone
            for name, param in self.model.named_parameters():
                if 'fc' in name:
                    classifier_params.append(param)
                else:
                    backbone_params.append(param)
        elif self.model_name in ['efficientnet_b0', 'mobilenet_v2']:
            # For EfficientNet/MobileNet, everything except classifier is backbone
            for name, param in self.model.named_parameters():
                if 'classifier' in name:
                    classifier_params.append(param)
                else:
                    backbone_params.append(param)
        
        # Create parameter groups with different learning rates
        param_groups = [
            {'params': backbone_params, 'lr': learning_rate * backbone_lr_factor},
            {'params': classifier_params, 'lr': learning_rate}
        ]
        
        # Create optimizer
        if optimizer_type == 'adam':
            optimizer = Adam(param_groups, lr=learning_rate)
        elif optimizer_type == 'sgd':
            optimizer = SGD(param_groups, lr=learning_rate, momentum=0.9)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_type}")
        
        return optimizer
    
    def get_scheduler(self, optimizer, scheduler_type='step'):
        """
        Get learning rate scheduler
        
        Parameters:
        optimizer: PyTorch optimizer
        scheduler_type (str): Type of scheduler ('step' or 'plateau')
        
        Returns:
        torch.optim.lr_scheduler: Configured scheduler
        """
        if scheduler_type == 'step':
            scheduler = StepLR(optimizer, step_size=7, gamma=0.1)
        elif scheduler_type == 'plateau':
            scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=3, 
                                        factor=0.1, verbose=True)
        else:
            raise ValueError(f"Unsupported scheduler: {scheduler_type}")
        
        return scheduler
    
    def forward(self, x):
        """
        Forward pass through the model
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        torch.Tensor: Output tensor
        """
        return self.model(x)
    
    def predict(self, x):
        """
        Make predictions
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        torch.Tensor: Predictions
        """
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(x)
            _, preds = torch.max(outputs, 1)
        return preds
    
    def predict_proba(self, x):
        """
        Get prediction probabilities
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        torch.Tensor: Prediction probabilities
        """
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(x)
            probabilities = F.softmax(outputs, dim=1)
        return probabilities

class ModelEnsemble:
    def __init__(self, models):
        """
        Initialize model ensemble
        
        Parameters:
        models (list): List of TransferLearningModel instances
        """
        self.models = models
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def predict(self, x):
        """
        Make ensemble predictions by averaging predictions
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        torch.Tensor: Ensemble predictions
        """
        predictions = []
        
        for model in self.models:
            model.model.eval()
            with torch.no_grad():
                outputs = model.model(x)
                predictions.append(outputs)
        
        # Average predictions
        avg_predictions = torch.stack(predictions).mean(dim=0)
        _, preds = torch.max(avg_predictions, 1)
        
        return preds
    
    def predict_proba(self, x):
        """
        Get ensemble prediction probabilities
        
        Parameters:
        x (torch.Tensor): Input tensor
        
        Returns:
        torch.Tensor: Ensemble prediction probabilities
        """
        probabilities = []
        
        for model in self.models:
            model.model.eval()
            with torch.no_grad():
                outputs = model.model(x)
                probs = F.softmax(outputs, dim=1)
                probabilities.append(probs)
        
        # Average probabilities
        avg_probabilities = torch.stack(probabilities).mean(dim=0)
        
        return avg_probabilities