"""
Train neural network on FEM-generated thermal data
Real physics instead of simplified analytical model
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from generate_fem_training_dataset import load_fem_dataset
from train import HeatNet  # Reuse same architecture

def train_fem_model(dataset_path='fem_training_data.pkl', 
                   model_save_path='heat_model_fem.pth',
                   epochs=8000,
                   learning_rate=0.001,
                   batch_size=None):
    """
    Train model on FEM dataset
    
    Parameters:
    - dataset_path: Path to FEM training data
    - model_save_path: Where to save trained model
    - epochs: Number of training epochs
    - learning_rate: AdamW learning rate
    - batch_size: Batch size (None = full batch)
    """
    print("=" * 60)
    print("Training PCB Heat AI on FEM Data (Real Physics)")
    print("=" * 60)
    
    # Load FEM dataset
    print("\n📂 Loading FEM dataset...")
    dataset = load_fem_dataset(dataset_path)
    X = torch.tensor(dataset['X'], dtype=torch.float32)
    y = torch.tensor(dataset['y'], dtype=torch.float32).reshape(-1, 1)
    
    print(f"  Training samples: {len(X):,}")
    print(f"  Input features: {X.shape[1]}")
    print(f"  Temperature range: {y.min().item():.2f}°C - {y.max().item():.2f}°C")
    
    # Create model (same architecture as before)
    print("\n🧠 Initializing neural network...")
    model = HeatNet()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Architecture: 11 → 64 → 64 → 32 → 1")
    print(f"  Total parameters: {total_params:,}")
    
    # Training setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = torch.nn.MSELoss()
    
    # Training loop
    print(f"\n🚀 Training for {epochs} epochs...")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Optimizer: AdamW")
    print(f"  Loss function: MSE")
    
    loss_history = []
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        if batch_size is None:
            # Full batch
            pred = model(X)
            loss = criterion(pred, y)
        else:
            # Mini-batch (for large datasets)
            indices = torch.randperm(len(X))[:batch_size]
            pred = model(X[indices])
            loss = criterion(pred, y[indices])
        
        loss.backward()
        optimizer.step()
        
        loss_history.append(loss.item())
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch:4d}: Loss = {loss.item():.4f}")
    
    final_loss = loss_history[-1]
    print(f"\n✅ Training complete!")
    print(f"  Final loss: {final_loss:.4f}")
    print(f"  Initial loss: {loss_history[0]:.4f}")
    print(f"  Improvement: {(1 - final_loss/loss_history[0])*100:.1f}%")
    
    # Evaluate on full dataset
    print("\n📊 Evaluating model...")
    model.eval()
    with torch.no_grad():
        predictions = model(X).numpy()
        actuals = y.numpy()
        
        mae = np.mean(np.abs(predictions - actuals))
        rmse = np.sqrt(np.mean((predictions - actuals)**2))
        max_error = np.max(np.abs(predictions - actuals))
        
        print(f"  Mean Absolute Error (MAE): {mae:.2f}°C")
        print(f"  Root Mean Square Error (RMSE): {rmse:.2f}°C")
        print(f"  Max Error: {max_error:.2f}°C")
        print(f"  Prediction range: {predictions.min():.2f}°C - {predictions.max():.2f}°C")
        print(f"  Actual range: {actuals.min():.2f}°C - {actuals.max():.2f}°C")
    
    # Save model
    torch.save(model.state_dict(), model_save_path)
    print(f"\n💾 Model saved to: {model_save_path}")
    
    # Visualize results
    print("\n📈 Generating visualizations...")
    fig = plt.figure(figsize=(18, 5))
    
    # 1. Training loss curve
    ax1 = fig.add_subplot(131)
    ax1.plot(loss_history, linewidth=2, color='blue', alpha=0.7)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('MSE Loss', fontsize=12)
    ax1.set_title('Training Loss Curve', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # 2. Prediction vs Actual scatter
    ax2 = fig.add_subplot(132)
    sample_size = min(5000, len(predictions))
    indices = np.random.choice(len(predictions), sample_size, replace=False)
    ax2.scatter(actuals[indices], predictions[indices], alpha=0.3, s=1, c='red')
    
    # Perfect prediction line
    min_temp = min(actuals.min(), predictions.min())
    max_temp = max(actuals.max(), predictions.max())
    ax2.plot([min_temp, max_temp], [min_temp, max_temp], 'k--', linewidth=2, label='Perfect Prediction')
    
    ax2.set_xlabel('Actual Temperature (°C)', fontsize=12)
    ax2.set_ylabel('Predicted Temperature (°C)', fontsize=12)
    ax2.set_title(f'Prediction Accuracy (MAE={mae:.2f}°C)', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')
    
    # 3. Error distribution
    ax3 = fig.add_subplot(133)
    errors = predictions - actuals
    ax3.hist(errors, bins=50, color='green', alpha=0.7, edgecolor='black')
    ax3.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    ax3.set_xlabel('Prediction Error (°C)', fontsize=12)
    ax3.set_ylabel('Frequency', fontsize=12)
    ax3.set_title('Error Distribution', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    viz_path = model_save_path.replace('.pth', '_training.png')
    plt.savefig(viz_path, dpi=150)
    print(f"  Saved training visualization to: {viz_path}")
    plt.close()
    
    return model, loss_history


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train on FEM thermal data')
    parser.add_argument('--dataset', type=str, default='fem_training_data.pkl', 
                       help='Path to FEM dataset')
    parser.add_argument('--epochs', type=int, default=8000, 
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001, 
                       help='Learning rate')
    parser.add_argument('--output', type=str, default='heat_model_fem.pth', 
                       help='Output model path')
    parser.add_argument('--quick', action='store_true', 
                       help='Quick training (1000 epochs on quick dataset)')
    
    args = parser.parse_args()
    
    if args.quick:
        print("🚀 Quick training mode")
        train_fem_model(
            dataset_path='fem_training_data_quick.pkl',
            model_save_path='heat_model_fem_quick.pth',
            epochs=1000,
            learning_rate=args.lr
        )
    else:
        print("🚀 Full training mode")
        train_fem_model(
            dataset_path=args.dataset,
            model_save_path=args.output,
            epochs=args.epochs,
            learning_rate=args.lr
        )
