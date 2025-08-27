"""
Data Augmentation Module for Fast Image Classification
"""
import torch
import torchvision.transforms as transforms
import numpy as np
import cv2
from PIL import Image

class DataAugmentor:
    def __init__(self, image_size=(224, 224)):
        """
        Initialize data augmentor
        
        Parameters:
        image_size (tuple): Target image size (height, width)
        """
        self.image_size = image_size
    
    def get_train_transforms(self):
        """
        Get training data transforms with augmentation
        
        Returns:
        torchvision.transforms.Compose: Training transforms
        """
        return transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def get_val_transforms(self):
        """
        Get validation data transforms without augmentation
        
        Returns:
        torchvision.transforms.Compose: Validation transforms
        """
        return transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def mixup(self, x, y, alpha=0.2):
        """
        Apply MixUp augmentation
        
        Parameters:
        x (torch.Tensor): Input images
        y (torch.Tensor): Labels (one-hot encoded)
        alpha (float): Beta distribution parameter
        
        Returns:
        tuple: (mixed_x, mixed_y)
        """
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1
        
        batch_size = x.size(0)
        index = torch.randperm(batch_size)
        
        mixed_x = lam * x + (1 - lam) * x[index, :]
        y_a, y_b = y, y[index]
        
        return mixed_x, y_a, y_b, lam
    
    def cutmix(self, x, y, alpha=1.0):
        """
        Apply CutMix augmentation
        
        Parameters:
        x (torch.Tensor): Input images
        y (torch.Tensor): Labels (one-hot encoded)
        alpha (float): Beta distribution parameter
        
        Returns:
        tuple: (mixed_x, mixed_y)
        """
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1
        
        batch_size = x.size(0)
        index = torch.randperm(batch_size)
        
        # Generate random bounding box
        bbx1, bby1, bbx2, bby2 = self._rand_bbox(x.size(), lam)
        
        # Apply CutMix
        x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
        
        # Adjust lambda to exactly match pixel ratio
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
        
        y_a, y_b = y, y[index]
        
        return x, y_a, y_b, lam
    
    def _rand_bbox(self, size, lam):
        """
        Generate random bounding box for CutMix
        
        Parameters:
        size (tuple): Image size
        lam (float): Lambda value
        
        Returns:
        tuple: (bbx1, bby1, bbx2, bby2)
        """
        W = size[2]
        H = size[3]
        cut_rat = np.sqrt(1. - lam)
        cut_w = np.int(W * cut_rat)
        cut_h = np.int(H * cut_rat)
        
        # Uniformly sample bounding box location
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        return bbx1, bby1, bbx2, bby2

class AdvancedAugmentor:
    def __init__(self, image_size=(224, 224)):
        """
        Initialize advanced data augmentor
        
        Parameters:
        image_size (tuple): Target image size (height, width)
        """
        self.image_size = image_size
    
    def auto_augment_policy(self):
        """
        Get AutoAugment policy
        
        Returns:
        torchvision.transforms.AutoAugmentPolicy: AutoAugment policy
        """
        try:
            from torchvision.transforms.autoaugment import AutoAugmentPolicy
            return AutoAugmentPolicy.IMAGENET
        except ImportError:
            print("AutoAugment not available. Using standard augmentations.")
            return None
    
    def get_advanced_train_transforms(self):
        """
        Get advanced training transforms
        
        Returns:
        torchvision.transforms.Compose: Advanced training transforms
        """
        transform_list = [
            transforms.Resize(self.image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        ]
        
        # Try to add AutoAugment if available
        try:
            from torchvision.transforms import AutoAugment, AutoAugmentPolicy
            transform_list.append(AutoAugment(AutoAugmentPolicy.IMAGENET))
        except ImportError:
            pass
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        return transforms.Compose(transform_list)
    
    def get_randaugment_transforms(self, num_ops=2, magnitude=9):
        """
        Get RandAugment transforms
        
        Parameters:
        num_ops (int): Number of augmentation operations
        magnitude (int): Magnitude of augmentation (0-30)
        
        Returns:
        torchvision.transforms.Compose: RandAugment transforms
        """
        try:
            from torchvision.transforms import RandAugment
            return transforms.Compose([
                transforms.Resize(self.image_size),
                RandAugment(num_ops=num_ops, magnitude=magnitude),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        except ImportError:
            print("RandAugment not available. Using standard augmentations.")
            return self.get_train_transforms()