"""
Minimal test: Train UNet on a SINGLE example to verify the architecture works
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from models.unet_v2 import RunawayNetV2
from PIL import Image, ImageDraw

def create_simple_example():
    """Create one simple PCB example"""
    resolution = 256
    
    # Simple copper map: one pad in center
    copper = np.zeros((resolution, resolution), dtype=np.float32)
    center = resolution // 2
    radius = 20
    for dx in range(-radius, radius+1):
        for dy in range(-radius, radius+1):
            if dx*dx + dy*dy <= radius*radius:
                x = center + dx
                y = center + dy
                if 0 <= x < resolution and 0 <= y < resolution:
                    copper[y, x] = 1.0
    
    # Simple power map: same location, 5W
    power = np.zeros((resolution, resolution), dtype=np.float32)
    for dx in range(-radius, radius+1):
        for dy in range(-radius, radius+1):
            if dx*dx + dy*dy <= radius*radius:
                x = center + dx
                y = center + dy
                if 0 <= x < resolution and 0 <= y < resolution:
                    power[y, x] = 5.0 / (np.pi * radius * radius)
    
    # Simple temperature: hot in center, cool at edges
    x = np.arange(resolution)
    y = np.arange(resolution)
    X, Y = np.meshgrid(x, y)
    dist = np.sqrt((X - center)**2 + (Y - center)**2)
    temp = 25.0 + 50.0 * np.exp(-dist / 30.0)  # 25°C ambient, peak 75°C
    
    return copper, power, temp.astype(np.float32)


def test_single_example():
    """Test if UNet can overfit to a single example"""
    print("=" * 70)
    print("🧪 MINIMAL TEST: Single Example Overfitting")
    print("=" * 70)
    print("Goal: Verify UNet architecture works by overfitting to 1 sample\n")
    
    # Create single example
    print("📦 Creating single training example...")
    copper, power, temp_true = create_simple_example()
    print(f"  Copper: {copper.shape}, range [{copper.min():.2f}, {copper.max():.2f}]")
    print(f"  Power: {power.shape}, range [{power.min():.4f}, {power.max():.4f}]")
    print(f"  Temp: {temp_true.shape}, range [{temp_true.min():.1f}°C, {temp_true.max():.1f}°C]")
    
    # Visualize input
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].imshow(copper, cmap='gray', origin='lower')
    axes[0].set_title('Copper Map')
    axes[0].axis('off')
    
    axes[1].imshow(power, cmap='YlOrRd', origin='lower')
    axes[1].set_title('Power Map (5W total)')
    axes[1].axis('off')
    
    im = axes[2].imshow(temp_true, cmap='hot', origin='lower')
    axes[2].set_title('Target Temperature')
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], label='°C')
    
    plt.tight_layout()
    plt.savefig('single_example_input.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: single_example_input.png\n")
    
    # Convert to tensors
    copper_tensor = torch.tensor(copper, dtype=torch.float32)
    power_tensor = torch.tensor(power, dtype=torch.float32)
    temp_tensor = torch.tensor(temp_true, dtype=torch.float32)
    
    # Stack as model input [1, 2, 256, 256]
    input_tensor = torch.stack([copper_tensor, power_tensor]).unsqueeze(0)
    target_tensor = temp_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, 256, 256]
    
    print(f"  Input shape: {input_tensor.shape}")
    print(f"  Target shape: {target_tensor.shape}\n")
    
    # Create model
    print("🧠 Creating UNet model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")
    
    model = RunawayNetV2().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}\n")
    
    input_tensor = input_tensor.to(device)
    target_tensor = target_tensor.to(device)
    
    # Training setup
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    print("🏋️  Training (should overfit quickly if architecture is correct)...")
    print("-" * 70)
    
    loss_history = []
    epochs = 200
    
    for epoch in range(epochs):
        model.train()
        
        # Forward pass
        optimizer.zero_grad()
        output = model(input_tensor)
        loss = criterion(output, target_tensor)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        loss_history.append(loss.item())
        
        # Print progress
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch:3d}: Loss = {loss.item():.6f}")
    
    print("-" * 70)
    
    # Test prediction
    print("\n🔮 Testing prediction...")
    model.eval()
    with torch.no_grad():
        prediction = model(input_tensor)
    
    pred_temp = prediction[0, 0].cpu().numpy()
    
    print(f"  Predicted temp range: [{pred_temp.min():.1f}°C, {pred_temp.max():.1f}°C]")
    print(f"  True temp range: [{temp_true.min():.1f}°C, {temp_true.max():.1f}°C]")
    print(f"  Final loss: {loss_history[-1]:.6f}")
    
    # Calculate error
    mae = np.abs(pred_temp - temp_true).mean()
    rmse = np.sqrt(((pred_temp - temp_true)**2).mean())
    print(f"  MAE: {mae:.2f}°C")
    print(f"  RMSE: {rmse:.2f}°C")
    
    # Visualize results
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # True temperature
    im0 = axes[0, 0].imshow(temp_true, cmap='hot', origin='lower', vmin=25, vmax=75)
    axes[0, 0].set_title('True Temperature', fontweight='bold')
    axes[0, 0].axis('off')
    plt.colorbar(im0, ax=axes[0, 0], label='°C')
    
    # Predicted temperature
    im1 = axes[0, 1].imshow(pred_temp, cmap='hot', origin='lower', vmin=25, vmax=75)
    axes[0, 1].set_title('Predicted Temperature', fontweight='bold')
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1], label='°C')
    
    # Error map
    error = np.abs(pred_temp - temp_true)
    im2 = axes[1, 0].imshow(error, cmap='Reds', origin='lower')
    axes[1, 0].set_title(f'Absolute Error (MAE={mae:.2f}°C)', fontweight='bold')
    axes[1, 0].axis('off')
    plt.colorbar(im2, ax=axes[1, 0], label='°C')
    
    # Training curve
    axes[1, 1].plot(loss_history, linewidth=2, color='orangered')
    axes[1, 1].set_xlabel('Epoch', fontsize=11)
    axes[1, 1].set_ylabel('MSE Loss', fontsize=11)
    axes[1, 1].set_title('Training Loss', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('single_example_results.png', dpi=150, bbox_inches='tight')
    print(f"\n📊 Saved: single_example_results.png")
    
    # Save model
    torch.save(model.state_dict(), 'models/unet_single_test.pth')
    print(f"💾 Saved: models/unet_single_test.pth")
    
    # Assessment
    print("\n" + "=" * 70)
    print("📋 ASSESSMENT")
    print("=" * 70)
    
    if rmse < 5.0:
        print("✅ SUCCESS: Model overfitted correctly!")
        print(f"   RMSE = {rmse:.2f}°C < 5°C threshold")
        print("   Architecture is working - ready for multi-sample training")
    elif rmse < 15.0:
        print("⚠️  PARTIAL: Model learned something but not perfect")
        print(f"   RMSE = {rmse:.2f}°C (target: <5°C)")
        print("   May need more training epochs or different hyperparameters")
    else:
        print("❌ FAILED: Model didn't learn")
        print(f"   RMSE = {rmse:.2f}°C (target: <5°C)")
        print("   Check architecture or data normalization")
    
    print("=" * 70)
    
    return model, loss_history, rmse


if __name__ == "__main__":
    model, history, rmse = test_single_example()
    
    print("\n🎯 Next steps:")
    if rmse < 5.0:
        print("  1. Architecture verified ✅")
        print("  2. Ready to train on multiple examples")
        print("  3. Run: python train_unet_quick.py")
    else:
        print("  1. Review architecture in models/unet_v2.py")
        print("  2. Check input/output shapes")
        print("  3. Try different learning rate or epochs")
