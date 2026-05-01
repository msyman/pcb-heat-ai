"""
Train TinyUNet on synthetic PCB dataset
"""

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import pickle
import time
from models.tiny_unet import TinyUNet

def train_on_synthetic_dataset(
    dataset_path='synthetic_pcb_dataset.pkl',
    epochs=50,          # Reduced from 200
    batch_size=16,      # Larger batches = fewer iterations
    learning_rate=3e-3, # Higher LR to converge faster
    model_save_path='models/unet_thermal.pth'
):
    """Train TinyUNet on synthetic PCB dataset"""
    
    print("=" * 70)
    print("🔥 Training TinyUNet on Synthetic PCB Dataset")
    print("=" * 70)
    
    # Load dataset
    print(f"\n📂 Loading dataset: {dataset_path}")
    with open(dataset_path, 'rb') as f:
        data = pickle.load(f)
    
    inputs = data['inputs']      # [N, 2, 256, 256]
    targets = data['targets']    # [N, 1, 256, 256]
    
    n_samples = len(inputs)
    print(f"  Samples: {n_samples}")
    print(f"  Input shape: {inputs.shape}")
    print(f"  Target shape: {targets.shape}")
    
    # Statistics
    print(f"\n📊 Dataset Statistics:")
    print(f"  Copper coverage: {inputs[:,0].mean()*100:.1f}% ± {inputs[:,0].std()*100:.1f}%")
    print(f"  Avg power: {inputs[:,1].sum(dim=(1,2)).mean():.2f}W")
    print(f"  Temp range: {targets.min():.1f}°C - {targets.max():.1f}°C")
    print(f"  Avg peak temp: {targets.max(dim=2)[0].max(dim=2)[0].mean():.1f}°C")
    
    # Split train/val (90/10)
    n_train = int(0.9 * n_samples)
    train_inputs = inputs[:n_train]
    train_targets = targets[:n_train]
    val_inputs = inputs[n_train:]
    val_targets = targets[n_train:]
    
    print(f"\n📐 Split:")
    print(f"  Training: {n_train} samples")
    print(f"  Validation: {n_samples - n_train} samples")
    
    # Create dataloaders
    train_dataset = TensorDataset(train_inputs, train_targets)
    val_dataset = TensorDataset(val_inputs, val_targets)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"  Batch size: {batch_size}")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # Model
    print(f"\n🧠 Creating TinyUNet...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")
    
    model = TinyUNet().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")
    
    # Training setup
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )
    
    print(f"\n🏋️  Training Configuration:")
    print(f"  Epochs: {epochs}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Optimizer: Adam")
    print(f"  Loss: MSE")
    print(f"  Scheduler: ReduceLROnPlateau")
    
    # Training loop
    print("\n" + "-" * 70)
    print("Training started...")
    print("-" * 70)
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    start_time = time.time()
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        
        for batch_inputs, batch_targets in train_loader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_inputs)
            loss = criterion(outputs, batch_targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch_inputs, batch_targets in val_loader:
                batch_inputs = batch_inputs.to(device)
                batch_targets = batch_targets.to(device)
                
                outputs = model(batch_inputs)
                loss = criterion(outputs, batch_targets)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Print progress
        if epoch % 5 == 0 or epoch == epochs - 1:  # Print every 5 epochs
            elapsed = time.time() - start_time
            eta = (elapsed / (epoch + 1)) * (epochs - epoch - 1)
            print(f"Epoch {epoch:3d}/{epochs}: "
                  f"Train={train_loss:.6f}, Val={val_loss:.6f} | "
                  f"LR={optimizer.param_groups[0]['lr']:.2e} | "
                  f"Time={elapsed:.0f}s, ETA={eta:.0f}s")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_save_path)
            if epoch % 10 == 0:  # Print less often
                print(f"  → Saved best model (val_loss: {best_val_loss:.6f})")
    
    total_time = time.time() - start_time
    
    print("-" * 70)
    print(f"✓ Training complete in {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Best val loss: {best_val_loss:.6f}")
    print(f"  Final train loss: {train_losses[-1]:.6f}")
    print(f"  Model saved: {model_save_path}")
    
    # Plot training curves
    print(f"\n📊 Plotting training curves...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curves
    ax1.plot(train_losses, label='Train Loss', linewidth=2, color='blue')
    ax1.plot(val_losses, label='Val Loss', linewidth=2, color='red')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('MSE Loss', fontsize=12)
    ax1.set_title('Training & Validation Loss', fontweight='bold', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Temperature error (convert MSE to RMSE in °C)
    train_rmse = [np.sqrt(loss) for loss in train_losses]
    val_rmse = [np.sqrt(loss) for loss in val_losses]
    
    ax2.plot(train_rmse, label='Train RMSE', linewidth=2, color='blue')
    ax2.plot(val_rmse, label='Val RMSE', linewidth=2, color='red')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('RMSE (°C)', fontsize=12)
    ax2.set_title('Temperature Prediction Error', fontweight='bold', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_curves_synthetic.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: training_curves_synthetic.png")
    
    # Test on random sample
    print(f"\n🔮 Testing on random validation sample...")
    model.eval()
    idx = np.random.randint(0, len(val_inputs))
    
    test_input = val_inputs[idx:idx+1].to(device)
    test_target = val_targets[idx:idx+1].to(device)
    
    with torch.no_grad():
        test_output = model(test_input)
    
    pred = test_output[0, 0].cpu().numpy()
    true = test_target[0, 0].cpu().numpy()
    copper = test_input[0, 0].cpu().numpy()
    power = test_input[0, 1].cpu().numpy()
    
    mae = np.abs(pred - true).mean()
    rmse = np.sqrt(((pred - true)**2).mean())
    
    print(f"  Predicted: {pred.min():.1f}°C - {pred.max():.1f}°C")
    print(f"  True: {true.min():.1f}°C - {true.max():.1f}°C")
    print(f"  MAE: {mae:.2f}°C")
    print(f"  RMSE: {rmse:.2f}°C")
    
    # Visualize test sample
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes[0, 0].imshow(copper, cmap='gray', origin='lower')
    axes[0, 0].set_title('Copper Layer', fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(power, cmap='YlOrRd', origin='lower')
    axes[0, 1].set_title(f'Power Map ({power.sum():.1f}W)', fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(true, cmap='hot', origin='lower')
    axes[0, 2].set_title('True Temperature', fontweight='bold')
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(pred, cmap='hot', origin='lower')
    axes[1, 0].set_title('Predicted Temperature', fontweight='bold')
    axes[1, 0].axis('off')
    
    error = np.abs(pred - true)
    im = axes[1, 1].imshow(error, cmap='Reds', origin='lower')
    axes[1, 1].set_title(f'Error (MAE={mae:.2f}°C)', fontweight='bold')
    axes[1, 1].axis('off')
    plt.colorbar(im, ax=axes[1, 1], label='°C')
    
    axes[1, 2].hist(error.flatten(), bins=50, color='red', alpha=0.7, edgecolor='black')
    axes[1, 2].set_xlabel('Error (°C)')
    axes[1, 2].set_ylabel('Pixel count')
    axes[1, 2].set_title('Error Distribution', fontweight='bold')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('test_prediction_synthetic.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: test_prediction_synthetic.png")
    
    print("\n" + "=" * 70)
    print("✅ TRAINING COMPLETE!")
    print("=" * 70)
    print(f"Model ready for real PCB inference:")
    print(f"  python test_unet_pic_programmer.py")
    print("=" * 70)
    
    return model, train_losses, val_losses


if __name__ == "__main__":
    train_on_synthetic_dataset(
        dataset_path='synthetic_pcb_dataset.pkl',
        epochs=50,           # Quick training
        batch_size=16,       # Larger batches
        learning_rate=3e-3,  # Faster convergence
        model_save_path='models/unet_thermal.pth'
    )
