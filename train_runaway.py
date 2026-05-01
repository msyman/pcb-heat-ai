"""
Thermal Runaway Predictor
Three-headed neural network for temperature, stability, and time-to-runaway prediction
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class RunawayNet(nn.Module):
    """
    Multi-task neural network with three prediction heads:
    1. Temperature regression (continuous)
    2. Stability classification (binary: stable/unstable)
    3. Time-to-runaway regression (continuous, only for unstable cases)
    """
    def __init__(self, input_dim=11):
        super().__init__()
        
        # Shared backbone (learns general thermal features)
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # Head 1: Temperature prediction (like original model)
        self.temp_head = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
        
        # Head 2: Stability classification (critical for safety)
        self.stability_head = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()  # Output probability 0-1
        )
        
        # Head 3: Time-to-runaway regression
        self.ttr_head = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Softplus()  # Ensure positive output
        )
    
    def forward(self, x):
        # Shared feature extraction
        features = self.backbone(x)
        
        # Three parallel predictions
        temperature = self.temp_head(features)
        stability = self.stability_head(features)
        time_to_runaway = self.ttr_head(features)
        
        return {
            'temperature': temperature,
            'stability': stability,
            'time_to_runaway': time_to_runaway
        }


def load_runaway_dataset(path='runaway_training_data.pkl'):
    """Load runaway training dataset"""
    with open(path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"Loaded runaway dataset from {path}")
    print(f"  Samples: {len(data['X']):,}")
    print(f"  Stable: {int(data['y_stable'].sum()):,} ({data['y_stable'].mean()*100:.1f}%)")
    print(f"  Unstable: {int((1-data['y_stable']).sum()):,}")
    print(f"  Temp range: {data['y_temperature'].min():.1f}°C - {data['y_temperature'].max():.1f}°C")
    
    return data


def train_runaway_model(dataset_path='runaway_training_data.pkl',
                       model_save_path='runaway_model.pth',
                       epochs=2000,
                       learning_rate=0.001,
                       stability_weight=10.0,
                       batch_size=8192):
    """
    Train three-headed model on runaway dataset
    
    Loss = MSE(temp) + stability_weight × BCE(stability) + MSE(ttr)
    """
    print("=" * 70)
    print("🔥 Training Thermal Runaway Oracle")
    print("=" * 70)
    
    # Load data
    data = load_runaway_dataset(dataset_path)
    
    X = torch.tensor(data['X'], dtype=torch.float32)
    y_temp = torch.tensor(data['y_temperature'], dtype=torch.float32).reshape(-1, 1)
    y_stable = torch.tensor(data['y_stable'], dtype=torch.float32).reshape(-1, 1)
    y_ttr = torch.tensor(data['y_time_to_runaway'], dtype=torch.float32).reshape(-1, 1)
    
    # Normalize time-to-runaway (log scale for better training)
    y_ttr_log = torch.log(y_ttr + 1.0)  # log(ttr + 1) to avoid log(0)
    
    print(f"\n📊 Training Configuration:")
    print(f"  Samples: {len(X):,}")
    print(f"  Epochs: {epochs}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Stability loss weight: {stability_weight}×")
    print(f"  Batch size: {batch_size}")
    print()
    
    # Device configuration (use GPU if available)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Training device: {device}")
    
    # Create model
    model = RunawayNet().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"🧠 Model Architecture:")
    print(f"  Backbone: 11 → 64 → 64 → 32")
    print(f"  Head 1 (Temperature): 32 → 16 → 1")
    print(f"  Head 2 (Stability): 32 → 16 → 8 → 1")
    print(f"  Head 3 (Time-to-runaway): 32 → 16 → 1")
    print(f"  Total parameters: {total_params:,}")
    print()
    
    # Optimizer and loss functions
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    criterion_temp = nn.MSELoss()
    criterion_stability = nn.BCELoss()
    criterion_ttr = nn.MSELoss()
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=200
    )
    
    # Create DataLoader for mini-batch training
    dataset = TensorDataset(X, y_temp, y_stable, y_ttr_log, y_ttr)
    dataloader = DataLoader(dataset, batch_size=batch_size,
                            shuffle=True, drop_last=False)
    
    # Training loop
    print("🚀 Training started...")
    loss_history = {'total': [], 'temp': [], 'stability': [], 'ttr': []}
    
    for epoch in range(epochs):
        model.train()
        epoch_tot = 0.0
        epoch_temp = 0.0
        epoch_stab = 0.0
        epoch_ttr = 0.0
        batch_count = 0
        
        for batch in dataloader:
            xb, tempb, stableb, ttr_log_b, _ = batch
            xb = xb.to(device)
            tempb = tempb.to(device)
            stableb = stableb.to(device)
            ttr_log_b = ttr_log_b.to(device)
            
            optimizer.zero_grad()
            outputs = model(xb)
            
            loss_temp = criterion_temp(outputs['temperature'], tempb)
            loss_stability = criterion_stability(outputs['stability'], stableb)
            
            unstable_mask = (stableb < 0.5).squeeze()
            if unstable_mask.any():
                ttr_pred_log = torch.log(outputs['time_to_runaway'][unstable_mask] + 1.0)
                loss_ttr = criterion_ttr(ttr_pred_log, ttr_log_b[unstable_mask])
            else:
                loss_ttr = torch.zeros(1, device=device)
            
            total_loss = loss_temp + stability_weight * loss_stability + loss_ttr
            total_loss.backward()
            optimizer.step()
            
            epoch_tot += total_loss.item()
            epoch_temp += loss_temp.item()
            epoch_stab += loss_stability.item()
            epoch_ttr += loss_ttr.item() if isinstance(loss_ttr, torch.Tensor) else loss_ttr
            batch_count += 1
        
        avg_total = epoch_tot / batch_count
        avg_temp = epoch_temp / batch_count
        avg_stab = epoch_stab / batch_count
        avg_ttr = epoch_ttr / batch_count
        
        loss_history['total'].append(avg_total)
        loss_history['temp'].append(avg_temp)
        loss_history['stability'].append(avg_stab)
        loss_history['ttr'].append(avg_ttr)
        scheduler.step(avg_total)
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch:4d}: Total={avg_total:.4f} | Temp={avg_temp:.4f} | "
                  f"Stability={avg_stab:.4f} | TTR={avg_ttr:.4f}")
    
    print(f"\n✅ Training complete!")
    print(f"  Final total loss: {loss_history['total'][-1]:.4f}")
    print(f"  Final stability loss: {loss_history['stability'][-1]:.4f}")
    
    # Evaluate
    print("\n📊 Model Evaluation...")
    model.eval()
    eval_loader = DataLoader(dataset, batch_size=batch_size,
                             shuffle=False, drop_last=False)
    temp_preds = []
    stability_preds = []
    ttr_preds = []
    
    with torch.no_grad():
        for xb, _, _, _, _ in eval_loader:
            xb = xb.to(device)
            outputs = model(xb)
            temp_preds.append(outputs['temperature'].cpu())
            stability_preds.append(outputs['stability'].cpu())
            ttr_preds.append(outputs['time_to_runaway'].cpu())
    
    temp_pred = torch.cat(temp_preds).numpy()
    stability_prob = torch.cat(stability_preds).numpy()
    ttr_pred = torch.cat(ttr_preds).numpy()
    
    temp_actual = y_temp.numpy()
    stability_actual = y_stable.numpy()
    ttr_actual = y_ttr.numpy()
    
    temp_mae = np.mean(np.abs(temp_pred - temp_actual))
    stability_pred = (stability_prob > 0.5).astype(float)
    stability_acc = (stability_pred == stability_actual).mean()
    
    unstable_mask = (stability_actual < 0.5).flatten()
    if unstable_mask.sum() > 0:
        ttr_mae = np.mean(np.abs(ttr_pred[unstable_mask] - ttr_actual[unstable_mask]))
    else:
        ttr_mae = 0.0
        
        print(f"  Temperature MAE: {temp_mae:.2f}°C")
        print(f"  Stability Accuracy: {stability_acc*100:.1f}%")
        print(f"  Time-to-runaway MAE: {ttr_mae:.2f}s")
        
        # Confusion matrix for stability
        tp = ((stability_pred == 1) & (stability_actual == 1)).sum()
        tn = ((stability_pred == 0) & (stability_actual == 0)).sum()
        fp = ((stability_pred == 1) & (stability_actual == 0)).sum()
        fn = ((stability_pred == 0) & (stability_actual == 1)).sum()
        
        print(f"\n  Stability Confusion Matrix:")
        print(f"    True Positives (detected stable): {int(tp):,}")
        print(f"    True Negatives (detected unstable): {int(tn):,}")
        print(f"    False Positives (missed runaway): {int(fp):,} ⚠️")
        print(f"    False Negatives (false alarm): {int(fn):,}")
        
        if fp > 0:
            print(f"    ⚠️  WARNING: {int(fp)} runaway cases missed!")
    
    # Save model
    torch.save(model.state_dict(), model_save_path)
    print(f"\n💾 Model saved to: {model_save_path}")
    
    # Visualize training
    print("\n📈 Generating training visualizations...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Loss curves
    ax = axes[0, 0]
    ax.plot(loss_history['total'], label='Total Loss', linewidth=2, alpha=0.7)
    ax.plot(loss_history['temp'], label='Temperature Loss', linewidth=2, alpha=0.7)
    ax.plot(loss_history['stability'], label=f'Stability Loss (×{stability_weight})', linewidth=2, alpha=0.7)
    ax.plot(loss_history['ttr'], label='TTR Loss', linewidth=2, alpha=0.7)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training Loss Curves', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # 2. Temperature predictions
    ax = axes[0, 1]
    sample_size = min(5000, len(temp_pred))
    indices = np.random.choice(len(temp_pred), sample_size, replace=False)
    ax.scatter(temp_actual[indices], temp_pred[indices], alpha=0.3, s=1, c='red')
    min_t, max_t = temp_actual.min(), temp_actual.max()
    ax.plot([min_t, max_t], [min_t, max_t], 'k--', linewidth=2, label='Perfect')
    ax.set_xlabel('Actual Temperature (°C)', fontsize=12)
    ax.set_ylabel('Predicted Temperature (°C)', fontsize=12)
    ax.set_title(f'Temperature Prediction (MAE={temp_mae:.2f}°C)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Stability classification
    ax = axes[1, 0]
    stability_prob_flat = stability_prob.flatten()
    ax.hist(stability_prob_flat[stability_actual.flatten() == 1], bins=50, alpha=0.5, 
            label='Actually Stable', color='green', density=True)
    ax.hist(stability_prob_flat[stability_actual.flatten() == 0], bins=50, alpha=0.5,
            label='Actually Unstable', color='red', density=True)
    ax.axvline(0.5, color='black', linestyle='--', linewidth=2, label='Threshold')
    ax.set_xlabel('Predicted Stability Probability', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(f'Stability Classification (Acc={stability_acc*100:.1f}%)', 
                fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Time-to-runaway predictions
    ax = axes[1, 1]
    if unstable_mask.sum() > 0:
        ax.scatter(ttr_actual[unstable_mask], ttr_pred[unstable_mask], alpha=0.5, s=10, c='orange')
        min_ttr, max_ttr = 0, min(ttr_actual[unstable_mask].max(), 100)
        ax.plot([min_ttr, max_ttr], [min_ttr, max_ttr], 'k--', linewidth=2, label='Perfect')
        ax.set_xlabel('Actual Time-to-Runaway (s)', fontsize=12)
        ax.set_ylabel('Predicted Time-to-Runaway (s)', fontsize=12)
        ax.set_title(f'Time-to-Runaway Prediction (MAE={ttr_mae:.2f}s)', 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
    else:
        ax.text(0.5, 0.5, 'No unstable samples in dataset', 
               ha='center', va='center', fontsize=14)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    
    plt.tight_layout()
    viz_path = model_save_path.replace('.pth', '_training.png')
    plt.savefig(viz_path, dpi=150)
    print(f"  Saved visualization to: {viz_path}")
    plt.close()
    
    return model, loss_history


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train thermal runaway predictor')
    parser.add_argument('--dataset', type=str, default='runaway_training_data.pkl',
                       help='Path to runaway dataset')
    parser.add_argument('--epochs', type=int, default=2000,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--stability-weight', type=float, default=10.0,
                       help='Weight for stability loss (critical for safety)')
    parser.add_argument('--output', type=str, default='runaway_model.pth',
                       help='Output model path')
    parser.add_argument('--quick', action='store_true',
                       help='Quick training (500 epochs)')
    parser.add_argument('--batch-size', type=int, default=8192,
                       help='Mini-batch size for training')
    
    args = parser.parse_args()
    
    epochs = args.epochs
    if args.quick:
        epochs = min(epochs, 500)
    
    print(f"🚀 {'Quick' if args.quick else 'Full'} training mode: {epochs} epochs")
    print()
    
    train_runaway_model(
        dataset_path=args.dataset,
        model_save_path=args.output,
        epochs=epochs,
        learning_rate=args.lr,
        stability_weight=args.stability_weight,
        batch_size=args.batch_size
    )
