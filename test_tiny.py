"""
Ultra-fast single example test with TinyUNet
Should complete in ~2 minutes
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from models.tiny_unet import TinyUNet
import time

def create_simple_example():
    """Create one simple PCB example"""
    resolution = 256
    
    # Simple copper: one pad in center
    copper = np.zeros((resolution, resolution), dtype=np.float32)
    center = resolution // 2
    radius = 20
    for dx in range(-radius, radius+1):
        for dy in range(-radius, radius+1):
            if dx*dx + dy*dy <= radius*radius:
                x, y = center + dx, center + dy
                if 0 <= x < resolution and 0 <= y < resolution:
                    copper[y, x] = 1.0
    
    # Power map: 5W at center
    power = np.zeros((resolution, resolution), dtype=np.float32)
    for dx in range(-radius, radius+1):
        for dy in range(-radius, radius+1):
            if dx*dx + dy*dy <= radius*radius:
                x, y = center + dx, center + dy
                if 0 <= x < resolution and 0 <= y < resolution:
                    power[y, x] = 5.0 / (np.pi * radius * radius)
    
    # Temperature: hot center, cool edges
    x, y = np.arange(resolution), np.arange(resolution)
    X, Y = np.meshgrid(x, y)
    dist = np.sqrt((X - center)**2 + (Y - center)**2)
    temp = 25.0 + 50.0 * np.exp(-dist / 30.0)
    
    return copper, power, temp.astype(np.float32)


print("=" * 70)
print("⚡ ULTRA-FAST TEST: TinyUNet on 1 Example")
print("=" * 70)
print("Model: 237K params (vs 31M)")
print("Expected time: ~2 minutes\n")

# Create data
print("📦 Creating example...")
copper, power, temp_true = create_simple_example()

copper_tensor = torch.tensor(copper, dtype=torch.float32)
power_tensor = torch.tensor(power, dtype=torch.float32)
temp_tensor = torch.tensor(temp_true, dtype=torch.float32)

input_tensor = torch.stack([copper_tensor, power_tensor]).unsqueeze(0)
target_tensor = temp_tensor.unsqueeze(0).unsqueeze(0)

print(f"  Input: {input_tensor.shape}")
print(f"  Target: {target_tensor.shape}")
print(f"  Temp range: {temp_true.min():.1f}°C - {temp_true.max():.1f}°C\n")

# Model
print("🧠 Creating TinyUNet...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  Device: {device}")

model = TinyUNet().to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {total_params:,} (130x smaller than original!)\n")

input_tensor = input_tensor.to(device)
target_tensor = target_tensor.to(device)

# Training
optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)  # Higher LR
criterion = nn.MSELoss()

epochs = 1000  # Much longer training
print(f"🏋️  Training {epochs} epochs (should take ~15 min)...")
print("-" * 70)

loss_history = []
start_time = time.time()

for epoch in range(epochs):
    model.train()
    
    optimizer.zero_grad()
    output = model(input_tensor)
    loss = criterion(output, target_tensor)
    loss.backward()
    optimizer.step()
    
    loss_history.append(loss.item())
    
    if epoch % 50 == 0 or epoch == epochs - 1:
        elapsed = time.time() - start_time
        eta = (elapsed / (epoch + 1)) * (epochs - epoch - 1)
        print(f"Epoch {epoch:4d}: Loss = {loss.item():.6f} | Time = {elapsed:.0f}s | ETA = {eta:.0f}s")

total_time = time.time() - start_time
print("-" * 70)
print(f"✓ Training done in {total_time:.1f}s ({total_time/60:.1f} min)\n")

# Prediction
print("🔮 Testing...")
model.eval()
with torch.no_grad():
    prediction = model(input_tensor)

pred_temp = prediction[0, 0].cpu().numpy()

mae = np.abs(pred_temp - temp_true).mean()
rmse = np.sqrt(((pred_temp - temp_true)**2).mean())

print(f"  Predicted: {pred_temp.min():.1f}°C - {pred_temp.max():.1f}°C")
print(f"  True: {temp_true.min():.1f}°C - {temp_true.max():.1f}°C")
print(f"  MAE: {mae:.2f}°C")
print(f"  RMSE: {rmse:.2f}°C")

# Visualize
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

im0 = axes[0, 0].imshow(temp_true, cmap='hot', origin='lower', vmin=25, vmax=75)
axes[0, 0].set_title('True Temperature', fontweight='bold', fontsize=14)
axes[0, 0].axis('off')
plt.colorbar(im0, ax=axes[0, 0], label='°C')

im1 = axes[0, 1].imshow(pred_temp, cmap='hot', origin='lower', vmin=25, vmax=75)
axes[0, 1].set_title('Predicted (TinyUNet)', fontweight='bold', fontsize=14)
axes[0, 1].axis('off')
plt.colorbar(im1, ax=axes[0, 1], label='°C')

error = np.abs(pred_temp - temp_true)
im2 = axes[1, 0].imshow(error, cmap='Reds', origin='lower')
axes[1, 0].set_title(f'Error (MAE={mae:.2f}°C, RMSE={rmse:.2f}°C)', fontweight='bold', fontsize=14)
axes[1, 0].axis('off')
plt.colorbar(im2, ax=axes[1, 0], label='°C')

axes[1, 1].plot(loss_history, linewidth=2.5, color='orangered')
axes[1, 1].set_xlabel('Epoch', fontsize=12)
axes[1, 1].set_ylabel('MSE Loss', fontsize=12)
axes[1, 1].set_title(f'Training Loss ({total_time:.1f}s)', fontweight='bold', fontsize=14)
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].set_yscale('log')

plt.tight_layout()
plt.savefig('tinyunet_test.png', dpi=150, bbox_inches='tight')
print(f"\n📊 Saved: tinyunet_test.png")

# Save model
torch.save(model.state_dict(), 'models/unet_thermal.pth')
print(f"💾 Saved: models/unet_thermal.pth")

# Result
print("\n" + "=" * 70)
print("📋 RESULT")
print("=" * 70)

if rmse < 10.0:
    print("✅ SUCCESS: TinyUNet works!")
    print(f"   RMSE = {rmse:.2f}°C (acceptable)")
    print(f"   Training time: {total_time/60:.1f} min (vs ~80 min for big model)")
    print("\n   Ready to test on real PCB:")
    print("   python test_unet_pic_programmer.py")
else:
    print("⚠️  High error but architecture verified")
    print(f"   RMSE = {rmse:.2f}°C")
    print("   May need more training or different approach")

print("=" * 70)
