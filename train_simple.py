"""
Simple non-batched training for runaway model
"""
import torch
import torch.nn as nn
import numpy as np
import pickle
from train_runaway import RunawayNet
import time

print("Loading dataset...")
with open('runaway_train_small.pkl', 'rb') as f:
    data = pickle.load(f)

X = torch.tensor(data['X'], dtype=torch.float32)
y_temp = torch.tensor(data['y_temperature'], dtype=torch.float32).reshape(-1, 1)
y_stable = torch.tensor(data['y_stable'], dtype=torch.float32).reshape(-1, 1)
y_ttr = torch.tensor(data['y_time_to_runaway'], dtype=torch.float32).reshape(-1, 1)
y_ttr_log = torch.log(y_ttr + 1.0)

print(f"Loaded {len(X):,} samples")
print(f"  Stable: {int(y_stable.sum()):,} ({y_stable.mean()*100:.1f}%)")
print(f"  Unstable: {int((1-y_stable).sum()):,}")

# Create model
model = RunawayNet()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
criterion_temp = nn.MSELoss()
criterion_stability = nn.BCELoss()
criterion_ttr = nn.MSELoss()

epochs = 50
stability_weight = 10.0

print(f"\nTraining for {epochs} epochs...")
start_time = time.time()

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    
    # Forward pass (all data at once)
    outputs = model(X)
    
    # Losses
    loss_temp = criterion_temp(outputs['temperature'], y_temp)
    loss_stability = criterion_stability(outputs['stability'], y_stable)
    
    # Time-to-runaway loss (only unstable)
    unstable_mask = (y_stable < 0.5).squeeze()
    if unstable_mask.any():
        ttr_pred_log = torch.log(outputs['time_to_runaway'][unstable_mask] + 1.0)
        loss_ttr = criterion_ttr(ttr_pred_log, y_ttr_log[unstable_mask])
    else:
        loss_ttr = torch.tensor(0.0)
    
    total_loss = loss_temp + stability_weight * loss_stability + loss_ttr
    
    # Backward pass
    total_loss.backward()
    optimizer.step()
    
    if epoch % 10 == 0 or epoch == epochs - 1:
        print(f"Epoch {epoch:3d}/{epochs}: Loss={total_loss.item():.4f} | "
              f"Temp={loss_temp.item():.4f} | Stability={loss_stability.item():.4f}")

elapsed = time.time() - start_time
print(f"\n✅ Training complete in {elapsed:.1f}s")

# Evaluate
model.eval()
with torch.no_grad():
    outputs = model(X)
    
    temp_pred = outputs['temperature'].numpy()
    stability_pred = (outputs['stability'].numpy() > 0.5).astype(float)
    stability_actual = y_stable.numpy()
    
    temp_mae = np.mean(np.abs(temp_pred - y_temp.numpy()))
    stability_acc = (stability_pred == stability_actual).mean()
    
    print(f"\n📊 Results:")
    print(f"  Temperature MAE: {temp_mae:.2f}°C")
    print(f"  Stability Accuracy: {stability_acc*100:.1f}%")

# Save model
torch.save(model.state_dict(), 'runaway_model_small.pth')
print(f"\n💾 Model saved to runaway_model_small.pth")
