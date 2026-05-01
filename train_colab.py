"""
GPU Training Script for Google Colab
Upload this file + runaway_training_data.pkl to Colab, then run
"""
import torch
import torch.nn as nn
import numpy as np
import pickle
import time

# Check GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  Training device: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Define model (copied from train_runaway.py for standalone use)
class RunawayNet(nn.Module):
    def __init__(self, input_dim=11):
        super().__init__()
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
        self.temp_head = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
        self.stability_head = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )
        self.ttr_head = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Softplus()
        )
    
    def forward(self, x):
        features = self.backbone(x)
        return {
            'temperature': self.temp_head(features),
            'stability': self.stability_head(features),
            'time_to_runaway': self.ttr_head(features)
        }

# Load dataset
print("\n📦 Loading dataset...")
with open('runaway_training_data.pkl', 'rb') as f:
    data = pickle.load(f)

X = torch.tensor(data['X'], dtype=torch.float32).to(device)
y_temp = torch.tensor(data['y_temperature'], dtype=torch.float32).reshape(-1, 1).to(device)
y_stable = torch.tensor(data['y_stable'], dtype=torch.float32).reshape(-1, 1).to(device)
y_ttr = torch.tensor(data['y_time_to_runaway'], dtype=torch.float32).reshape(-1, 1).to(device)
y_ttr_log = torch.log(y_ttr + 1.0)

print(f"Loaded {len(X):,} samples")
print(f"  Stable: {int(y_stable.sum().item()):,} ({y_stable.mean().item()*100:.1f}%)")
print(f"  Unstable: {int((1-y_stable).sum().item()):,}")

# Create model
model = RunawayNet().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=50)

criterion_temp = nn.MSELoss()
criterion_stability = nn.BCELoss()
criterion_ttr = nn.MSELoss()

# Training settings
epochs = 2500  # 5x longer training
stability_weight = 10.0
print(f"\n🚀 Training for {epochs} epochs (extended for better accuracy)...")

start_time = time.time()
best_loss = float('inf')

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    
    # Forward pass
    outputs = model(X)
    
    # Compute losses
    loss_temp = criterion_temp(outputs['temperature'], y_temp)
    loss_stability = criterion_stability(outputs['stability'], y_stable)
    
    # Time-to-runaway loss (only unstable)
    unstable_mask = (y_stable < 0.5).squeeze()
    if unstable_mask.any():
        ttr_pred_log = torch.log(outputs['time_to_runaway'][unstable_mask] + 1.0)
        loss_ttr = criterion_ttr(ttr_pred_log, y_ttr_log[unstable_mask])
    else:
        loss_ttr = torch.tensor(0.0, device=device)
    
    total_loss = loss_temp + stability_weight * loss_stability + loss_ttr
    
    # Backward pass
    total_loss.backward()
    optimizer.step()
    scheduler.step(total_loss)
    
    # Save best model
    if total_loss.item() < best_loss:
        best_loss = total_loss.item()
        torch.save(model.state_dict(), 'runaway_model_best.pth')
    
    # Progress
    if epoch % 50 == 0 or epoch == epochs - 1:
        elapsed = time.time() - start_time
        print(f"Epoch {epoch:3d}/{epochs} [{elapsed:.1f}s]: Loss={total_loss.item():.4f} | "
              f"Temp={loss_temp.item():.4f} | Stability={loss_stability.item():.4f}")

elapsed = time.time() - start_time
print(f"\n✅ Training complete in {elapsed:.1f}s ({elapsed/60:.1f} min)")

# Final evaluation
print("\n📊 Evaluating model...")
model.eval()
with torch.no_grad():
    outputs = model(X)
    
    temp_pred = outputs['temperature'].cpu().numpy()
    temp_actual = y_temp.cpu().numpy()
    temp_mae = np.mean(np.abs(temp_pred - temp_actual))
    
    stability_prob = outputs['stability'].cpu().numpy()
    stability_pred = (stability_prob > 0.5).astype(float)
    stability_actual = y_stable.cpu().numpy()
    stability_acc = (stability_pred == stability_actual).mean()
    
    # Confusion matrix
    tp = ((stability_pred == 1) & (stability_actual == 1)).sum()
    tn = ((stability_pred == 0) & (stability_actual == 0)).sum()
    fp = ((stability_pred == 1) & (stability_actual == 0)).sum()
    fn = ((stability_pred == 0) & (stability_actual == 1)).sum()
    
    print(f"  Temperature MAE: {temp_mae:.2f}°C")
    print(f"  Stability Accuracy: {stability_acc*100:.1f}%")
    print(f"\n  Confusion Matrix:")
    print(f"    True Positives: {int(tp):,}")
    print(f"    True Negatives: {int(tn):,}")
    print(f"    False Positives (missed runaway): {int(fp):,} ⚠️")
    print(f"    False Negatives (false alarm): {int(fn):,}")

# Save final model
torch.save(model.state_dict(), 'runaway_model.pth')
print(f"\n💾 Model saved to: runaway_model.pth")
print("\n📥 Download this file back to your local machine!")
