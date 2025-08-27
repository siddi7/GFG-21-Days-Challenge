"""Main script for 04-image-classification-transfer"""
import argparse
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import os
import time

# Import custom modules
from src.transfer_model import TransferLearningModel, ModelEnsemble
from src.data_augmentation import DataAugmentor, AdvancedAugmentor
from src.model_compression import ModelPruner, ModelQuantizer, ModelDistiller, compare_model_sizes

def create_sample_data():
    """Create sample CIFAR-10 dataset for demonstration"""
    print("Creating sample CIFAR-10 dataset for demonstration...")
    
    # Define transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Create sample dataset
    trainset = torchvision.datasets.FakeData(
        size=1000, 
        image_size=(3, 32, 32), 
        num_classes=10, 
        transform=transform
    )
    
    testset = torchvision.datasets.FakeData(
        size=200, 
        image_size=(3, 32, 32), 
        num_classes=10, 
        transform=transform
    )
    
    trainloader = DataLoader(trainset, batch_size=32, shuffle=True)
    testloader = DataLoader(testset, batch_size=32, shuffle=False)
    
    return trainloader, testloader

def train_model(model, trainloader, testloader, epochs=5):
    """
    Train the model
    
    Parameters:
    model: TransferLearningModel instance
    trainloader: Training data loader
    testloader: Test data loader
    epochs (int): Number of training epochs
    
    Returns:
    dict: Training history
    """
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = model.get_optimizer(learning_rate=0.001, optimizer_type='adam')
    scheduler = model.get_scheduler(optimizer, scheduler_type='step')
    
    # Move model to device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.model = model.model.to(device)
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    print("Starting training...")
    
    for epoch in range(epochs):
        # Training phase
        model.model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, target) in enumerate(trainloader):
            data, target = data.to(device), target.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model.model(data)
            loss = criterion(outputs, target)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += target.size(0)
            train_correct += predicted.eq(target).sum().item()
            
            # Print progress
            if batch_idx % 50 == 0:
                print(f'Epoch: {epoch+1}/{epochs}, Batch: {batch_idx}, '
                      f'Loss: {loss.item():.4f}')
        
        # Validation phase
        model.model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, target in testloader:
                data, target = data.to(device), target.to(device)
                outputs = model.model(data)
                loss = criterion(outputs, target)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += target.size(0)
                val_correct += predicted.eq(target).sum().item()
        
        # Calculate average losses and accuracies
        avg_train_loss = train_loss / len(trainloader)
        avg_train_acc = 100. * train_correct / train_total
        avg_val_loss = val_loss / len(testloader)
        avg_val_acc = 100. * val_correct / val_total
        
        # Update history
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(avg_val_acc)
        
        # Step scheduler
        if isinstance(scheduler, torch.optim.lr_scheduler.StepLR):
            scheduler.step()
        
        # Print epoch statistics
        print(f'Epoch {epoch+1}/{epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}, Train Acc: {avg_train_acc:.2f}%')
        print(f'  Val Loss: {avg_val_loss:.4f}, Val Acc: {avg_val_acc:.2f}%')
        print()
    
    return history

def evaluate_model(model, testloader):
    """
    Evaluate the model
    
    Parameters:
    model: TransferLearningModel instance
    testloader: Test data loader
    
    Returns:
    dict: Evaluation metrics
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.model = model.model.to(device)
    
    model.model.eval()
    correct = 0
    total = 0
    test_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for data, target in testloader:
            data, target = data.to(device), target.to(device)
            outputs = model.model(data)
            loss = criterion(outputs, target)
            
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    accuracy = 100. * correct / total
    avg_loss = test_loss / len(testloader)
    
    return {
        'accuracy': accuracy,
        'loss': avg_loss,
        'correct': correct,
        'total': total
    }

def main():
    print("Starting 04-image-classification-transfer...")
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Fast Image Classification with Transfer Learning')
    parser.add_argument('--dataset', type=str, default='cifar10', 
                        help='Dataset to use (cifar10, imagenet)')
    parser.add_argument('--model', type=str, default='resnet50',
                        help='Model architecture (resnet50, efficientnet_b0, mobilenet_v2)')
    parser.add_argument('--epochs', type=int, default=5,
                        help='Number of training epochs')
    parser.add_argument('--mode', type=str, default='train',
                        help='Mode: train or evaluate')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Path to pre-trained model for evaluation')
    args = parser.parse_args()
    
    # Create data loaders
    try:
        trainloader, testloader = create_sample_data()
        print(f"Created sample dataset with {len(trainloader.dataset)} training samples "
              f"and {len(testloader.dataset)} test samples")
    except Exception as e:
        print(f"Error creating dataset: {e}")
        return
    
    # Initialize model
    print(f"Initializing {args.model} model...")
    model = TransferLearningModel(model_name=args.model, num_classes=10, pretrained=True)
    
    # Freeze backbone for faster training
    model.freeze_backbone()
    print("Backbone layers frozen for transfer learning")
    
    if args.mode == 'train':
        # Train model
        print("Training model...")
        start_time = time.time()
        history = train_model(model, trainloader, testloader, epochs=args.epochs)
        training_time = time.time() - start_time
        print(f"Training completed in {training_time:.2f} seconds")
        
        # Evaluate model
        print("Evaluating model...")
        metrics = evaluate_model(model, testloader)
        print(f"Test Accuracy: {metrics['accuracy']:.2f}%")
        print(f"Test Loss: {metrics['loss']:.4f}")
        
        # Save model
        os.makedirs('models', exist_ok=True)
        model_path = f"models/{args.model}_transfer_model.pth"
        torch.save(model.model.state_dict(), model_path)
        print(f"Model saved to {model_path}")
        
        # Demonstrate model compression
        print("\nDemonstrating model compression techniques...")
        
        # 1. Pruning
        print("Applying model pruning...")
        pruner = ModelPruner(model.model)
        pruner.prune_weights(pruning_ratio=0.3)
        
        # Evaluate pruned model
        pruned_metrics = evaluate_model(model, testloader)
        print(f"Pruned Model Accuracy: {pruned_metrics['accuracy']:.2f}%")
        
        # 2. Quantization
        print("Applying model quantization...")
        quantizer = ModelQuantizer(model.model)
        quantized_model = quantizer.quantize_dynamic()
        
        # Note: Quantized model evaluation would require special handling
        print("Quantization completed.")
        
        # 3. Model ensemble
        print("Creating model ensemble...")
        # Create additional models for ensemble
        model2 = TransferLearningModel(model_name='mobilenet_v2', num_classes=10, pretrained=True)
        model3 = TransferLearningModel(model_name='efficientnet_b0', num_classes=10, pretrained=True)
        
        # Create ensemble
        ensemble = ModelEnsemble([model, model2, model3])
        print("Model ensemble created with 3 models.")
        
        # Compare model sizes
        print("\nModel Size Comparison:")
        size_comparison = compare_model_sizes(model.model, quantized_model)
        print(f"Original Model Parameters: {size_comparison['original_params']:,}")
        print(f"Compressed Model Parameters: {size_comparison['compressed_params']:,}")
        print(f"Size Reduction: {size_comparison['size_reduction_percent']:.2f}%")
    
    elif args.mode == 'evaluate':
        # Load pre-trained model
        if args.model_path and os.path.exists(args.model_path):
            try:
                model.model.load_state_dict(torch.load(args.model_path))
                print(f"Loaded model from {args.model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
                return
        else:
            print("No valid model path provided. Using randomly initialized model.")
        
        # Evaluate model
        print("Evaluating model...")
        metrics = evaluate_model(model, testloader)
        print(f"Test Accuracy: {metrics['accuracy']:.2f}%")
        print(f"Test Loss: {metrics['loss']:.4f}")
    
    print("\nFor real training, please use actual datasets like CIFAR-10 or ImageNet.")
    print("Execution completed successfully!")

if __name__ == "__main__":
    main()