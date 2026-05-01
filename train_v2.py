"""
Training Script for U-Net Thermal Prediction Model (V2)

Trains image-to-image model:
Input: (copper_map, power_map) [2, 256, 256]
Output: temperature_map [1, 256, 256]

Designed for Google Colab with GPU acceleration.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import pickle
from pathlib import Path
import time
import matplotlib.pyplot as plt
from tqdm import tqdm

# Import model
import sys
sys.path.append(str(Path(__file__).parent))
from models.unet_v2 import RunawayNetV2, RunawayNetV2Lite


class ThermalImageDataset(Dataset):
    """
    PyTorch Dataset for image-based thermal data
    """
    def __init__(self, data_list):
        """
        Args:
            data_list: List of dicts with keys:
                - copper_map: [256, 256]
                - power_map: [256, 256]
                - temperature_map: [256, 256]
        """
        self.data = data_list
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        
        # Input: stack copper and power maps [2, 256, 256]
        copper = torch.tensor(sample['copper_map'], dtype=torch.float32).unsqueeze(0)
        power = torch.tensor(sample['power_map'], dtype=torch.float32).unsqueeze(0)
        input_tensor = torch.cat([copper, power], dim=0)
        
        # Target: temperature map [1, 256, 256]
        target = torch.tensor(sample['temperature_map'], dtype=torch.float32).unsqueeze(0)
        
        return input_tensor, target


def train_model(model, train_loader, val_loader, 
               n_epochs=50, lr=1e-4, device='cuda',
               checkpoint_dir='checkpoints',
               model_name='heat_model_v2.pth'):
    """
    Train U-Net model
    
    Args:
        model: PyTorch model (RunawayNetV2)
        train_loader: Training data loader
        val_loader: Validation data loader
        n_epochs: Number of training epochs
        lr: Learning rate
        device: 'cuda' or 'cpu'
        checkpoint_dir: Directory to save checkpoints
        model_name: Final model filename
    
    Returns:
        dict with training history
    """
    Path(checkpoint_dir).mkdir(exist_ok=True)
    
    model = model.to(device)
    
    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_mae': [],
        'val_mae': [],
        'lr': []
    }
    
    best_val_loss = float('inf')
    
    print("=" * 70)
    print(f"Training U-Net on {device.upper()}")
    print(f"Model: {model.__class__.__name__}")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Epochs: {n_epochs}, Initial LR: {lr}")
    print("=" * 70)
    
    for epoch in range(n_epochs):
        epoch_start = time.time()
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_mae = 0.0
        
        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs} [Train]") as pbar:
            for inputs, targets in pbar:
                inputs = inputs.to(device)
                targets = targets.to(device)
                
                # Forward pass
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                # Metrics
                batch_mae = torch.abs(outputs - targets).mean().item()
                train_loss += loss.item()
                train_mae += batch_mae
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 
                                'mae': f'{batch_mae:.2f}°C'})
        
        train_loss /= len(train_loader)
        train_mae /= len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_mae = 0.0
        
        with torch.no_grad():
            with tqdm(val_loader, desc=f"Epoch {epoch+1}/{n_epochs} [Val]") as pbar:
                for inputs, targets in pbar:
                    inputs = inputs.to(device)
                    targets = targets.to(device)
                    
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    
                    batch_mae = torch.abs(outputs - targets).mean().item()
                    val_loss += loss.item()
                    val_mae += batch_mae
                    
                    pbar.set_postfix({'loss': f'{loss.item():.4f}', 
                                    'mae': f'{batch_mae:.2f}°C'})
        
        val_loss /= len(val_loader)
        val_mae /= len(val_loader)
        
        # Update learning rate
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_mae'].append(train_mae)
        history['val_mae'].append(val_mae)
        history['lr'].append(current_lr)
        
        epoch_time = time.time() - epoch_start
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1}/{n_epochs} ({epoch_time:.1f}s)")
        print(f"  Train Loss: {train_loss:.4f}, MAE: {train_mae:.2f}°C")
        print(f"  Val Loss:   {val_loss:.4f}, MAE: {val_mae:.2f}°C")
        print(f"  LR: {current_lr:.2e}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f'{checkpoint_dir}/best_{model_name}')
            print(f"  ✓ New best model saved! (Val Loss: {val_loss:.4f})")
        
        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'history': history
            }, f'{checkpoint_dir}/checkpoint_epoch_{epoch+1}.pth')
        
        print("-" * 70)
    
    # Save final model
    torch.save(model.state_dict(), model_name)
    print(f"\n✅ Training complete! Final model saved to: {model_name}")
    
    return history


def plot_training_history(history, save_path='training_history.png'):
    """Plot training curves"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train')
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Validation')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # MAE
    axes[1].plot(epochs, history['train_mae'], 'b-', label='Train')
    axes[1].plot(epochs, history['val_mae'], 'r-', label='Validation')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Mean Absolute Error (°C)')
    axes[1].set_title('Temperature Prediction Error')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Learning rate
    axes[2].plot(epochs, history['lr'], 'g-')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_title('Learning Rate Schedule')
    axes[2].set_yscale('log')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Training history saved to: {save_path}")
    plt.close()


def visualize_predictions(model, dataset, n_samples=5, 
                         save_path='predictions_v2.png', device='cuda'):
    """Visualize model predictions vs ground truth"""
    model.eval()
    model = model.to(device)
    
    # Random samples
    indices = np.random.choice(len(dataset), min(n_samples, len(dataset)), replace=False)
    
    fig, axes = plt.subplots(n_samples, 4, figsize=(20, 5 * n_samples))
    
    with torch.no_grad():
        for idx, sample_idx in enumerate(indices):
            sample = dataset.data[sample_idx]
            
            # Prepare input
            copper = torch.tensor(sample['copper_map'], dtype=torch.float32).unsqueeze(0)
            power = torch.tensor(sample['power_map'], dtype=torch.float32).unsqueeze(0)
            input_tensor = torch.cat([copper, power], dim=0).unsqueeze(0).to(device)
            
            # Prediction
            pred = model(input_tensor).cpu().squeeze().numpy()
            target = sample['temperature_map']
            
            # Error map
            error = np.abs(pred - target)
            
            ax_row = axes[idx] if n_samples > 1 else axes
            
            # Copper + Power overlay
            ax_row[0].imshow(sample['copper_map'], cmap='gray', alpha=0.5, origin='lower')
            im0 = ax_row[0].imshow(sample['power_map'], cmap='hot', alpha=0.5, origin='lower')
            ax_row[0].set_title(f"Sample {sample_idx}\nInput (Copper + Power)")
            ax_row[0].axis('off')
            plt.colorbar(im0, ax=ax_row[0], fraction=0.046, label='W/m²')
            
            # Ground truth
            im1 = ax_row[1].imshow(target, cmap='jet', vmin=25, vmax=target.max(), origin='lower')
            ax_row[1].set_title(f"Ground Truth\nMax: {target.max():.1f}°C")
            ax_row[1].axis('off')
            plt.colorbar(im1, ax=ax_row[1], fraction=0.046, label='°C')
            
            # Prediction
            im2 = ax_row[2].imshow(pred, cmap='jet', vmin=25, vmax=target.max(), origin='lower')
            ax_row[2].set_title(f"Prediction\nMax: {pred.max():.1f}°C")
            ax_row[2].axis('off')
            plt.colorbar(im2, ax=ax_row[2], fraction=0.046, label='°C')
            
            # Error map
            im3 = ax_row[3].imshow(error, cmap='Reds', vmin=0, vmax=error.max(), origin='lower')
            ax_row[3].set_title(f"Absolute Error\nMAE: {error.mean():.2f}°C, Max: {error.max():.2f}°C")
            ax_row[3].axis('off')
            plt.colorbar(im3, ax=ax_row[3], fraction=0.046, label='°C')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Predictions visualization saved to: {save_path}")
    plt.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train U-Net thermal model')
    parser.add_argument('--dataset', type=str, default='image_dataset_v2.pkl',
                       help='Path to dataset pickle file')
    parser.add_argument('--model', type=str, choices=['full', 'lite'], default='lite',
                       help='Model size: full (~31M params) or lite (~7M params)')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--val_split', type=float, default=0.1,
                       help='Validation split ratio')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device: cuda or cpu')
    parser.add_argument('--output', type=str, default='heat_model_v2.pth',
                       help='Output model filename')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("U-Net Thermal Model Training (V2)")
    print("=" * 70)
    
    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("⚠️  CUDA not available, using CPU")
        args.device = 'cpu'
    
    # Load dataset
    print(f"\n📂 Loading dataset: {args.dataset}")
    with open(args.dataset, 'rb') as f:
        data_list = pickle.load(f)
    
    print(f"✓ Loaded {len(data_list):,} samples")
    
    # Create dataset and loaders
    dataset = ThermalImageDataset(data_list)
    
    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size
    
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                             shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, 
                           shuffle=False, num_workers=0)
    
    print(f"✓ Train: {train_size:,} samples, Val: {val_size:,} samples")
    print(f"✓ Batch size: {args.batch_size}")
    
    # Create model
    print(f"\n🏗️  Creating model: {args.model}")
    if args.model == 'full':
        model = RunawayNetV2()
    else:
        model = RunawayNetV2Lite()
    
    print(f"✓ Parameters: {model.count_parameters():,}")
    
    # Train
    print(f"\n🚀 Starting training...")
    history = train_model(
        model, train_loader, val_loader,
        n_epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        model_name=args.output
    )
    
    # Plot results
    print("\n📊 Plotting training history...")
    plot_training_history(history)
    
    # Visualize predictions
    print("\n🎨 Visualizing predictions...")
    visualize_predictions(model, dataset, device=args.device)
    
    print("\n" + "=" * 70)
    print("✅ Training complete!")
    print(f"📦 Model saved to: {args.output}")
    print(f"📊 Final validation MAE: {history['val_mae'][-1]:.2f}°C")
    print("=" * 70)
    print("\nNext steps:")
    print("  1. Download heat_model_v2.pth")
    print("  2. Test with: python test_model_v2.py")
    print("  3. Integrate into Streamlit app")
