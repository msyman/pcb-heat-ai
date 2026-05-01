"""
Quick UNet training with analytical thermal model (fast, no FEM)
For immediate Phase 1 testing - trains in ~2 minutes
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
from models.unet_v2 import RunawayNetV2
from PIL import Image, ImageDraw

def analytical_temp_2d(x, y, cx, cy, power, k=0.5):
    """
    Simple 2D heat diffusion (analytical solution)
    Much faster than FEM, good enough for initial training
    """
    r = np.sqrt((x - cx)**2 + (y - cy)**2) + 1e-6  # Distance from heat source
    return 25.0 + (power / (2 * np.pi * k)) * np.exp(-r / 20.0)  # °C

class QuickPCBDataset(Dataset):
    """Fast synthetic dataset using analytical thermal model"""
    def __init__(self, n_samples=200, resolution=256):
        self.n_samples = n_samples
        self.resolution = resolution
        self.samples = []
        
        print(f"Generating {n_samples} quick training samples...")
        start = time.time()
        
        for i in range(n_samples):
            # Random number of components (1-5)
            n_comp = np.random.randint(1, 6)
            
            # Random component positions and powers
            components = []
            for _ in range(n_comp):
                cx = np.random.uniform(0.2, 0.8) * resolution
                cy = np.random.uniform(0.2, 0.8) * resolution
                power = np.random.uniform(0.5, 5.0)  # 0.5W - 5W
                components.append((cx, cy, power))
            
            # Create copper map (pads + traces)
            copper_map = self._create_copper(components)
            
            # Create power map
            power_map = self._create_power(components)
            
            # Calculate analytical temperature
            temp_map = self._calculate_temp(components)
            
            # Convert to tensors
            copper_tensor = torch.tensor(copper_map, dtype=torch.float32)
            power_tensor = torch.tensor(power_map, dtype=torch.float32)
            temp_tensor = torch.tensor(temp_map, dtype=torch.float32)
            
            self.samples.append((copper_tensor, power_tensor, temp_tensor))
        
        elapsed = time.time() - start
        print(f"✓ Generated {len(self.samples)} samples in {elapsed:.1f}s ({elapsed/n_samples*1000:.1f}ms each)")
    
    def _create_copper(self, components):
        """Create copper layer with pads and traces"""
        img = Image.new('L', (self.resolution, self.resolution), 0)
        draw = ImageDraw.Draw(img)
        
        # Draw component pads
        for cx, cy, power in components:
            radius = 8  # Pad radius in pixels
            draw.ellipse([cx-radius, cy-radius, cx+radius, cy+radius], fill=255)
        
        # Add random traces between components
        for i in range(len(components)):
            if i < len(components) - 1:
                cx1, cy1, _ = components[i]
                cx2, cy2, _ = components[i+1]
                draw.line([cx1, cy1, cx2, cy2], fill=180, width=3)
        
        # Add some random traces
        for _ in range(len(components) * 2):
            x1 = np.random.randint(0, self.resolution)
            y1 = np.random.randint(0, self.resolution)
            x2 = np.random.randint(0, self.resolution)
            y2 = np.random.randint(0, self.resolution)
            draw.line([x1, y1, x2, y2], fill=150, width=2)
        
        return np.array(img, dtype=np.float32) / 255.0
    
    def _create_power(self, components):
        """Create power density map"""
        power_map = np.zeros((self.resolution, self.resolution), dtype=np.float32)
        
        for cx, cy, power in components:
            radius = 8
            # Distribute power over pad area
            for dx in range(-radius, radius+1):
                for dy in range(-radius, radius+1):
                    if dx*dx + dy*dy <= radius*radius:
                        px = int(np.clip(cx + dx, 0, self.resolution-1))
                        py = int(np.clip(cy + dy, 0, self.resolution-1))
                        power_map[py, px] += power / (np.pi * radius * radius)
        
        return power_map
    
    def _calculate_temp(self, components):
        """Calculate temperature using analytical model"""
        temp_map = np.full((self.resolution, self.resolution), 25.0, dtype=np.float32)
        
        # Create coordinate grids
        x = np.arange(self.resolution)
        y = np.arange(self.resolution)
        X, Y = np.meshgrid(x, y)
        
        # Superposition: add temperature contribution from each component
        for cx, cy, power in components:
            temp_contribution = analytical_temp_2d(X, Y, cx, cy, power)
            temp_map += (temp_contribution - 25.0)  # Subtract ambient, then add
        
        return temp_map
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        copper, power, temp = self.samples[idx]
        input_tensor = torch.stack([copper, power])  # [2, H, W]
        return input_tensor, temp.unsqueeze(0)  # [2, H, W], [1, H, W]


def train_quick(n_samples=200, epochs=50, batch_size=4, lr=1e-4):
    """Quick training for immediate testing"""
    print("=" * 70)
    print("🚀 QUICK UNet Training (Analytical Model)")
    print("=" * 70)
    print("⚡ Using fast analytical thermal model instead of FEM")
    print("   Training time: ~2-3 minutes (vs 10+ min for FEM)")
    print()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}\n")
    
    # Dataset
    print(f"📊 Dataset: {n_samples} samples, {256}×{256} resolution")
    dataset = QuickPCBDataset(n_samples=n_samples, resolution=256)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    print(f"   Batches: {len(dataloader)} (batch_size={batch_size})\n")
    
    # Model
    print(f"🧠 Model: RunawayNetV2 (U-Net)")
    model = RunawayNetV2().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {total_params:,}\n")
    
    # Training setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    print(f"🏋️  Training: {epochs} epochs, lr={lr}")
    print("-" * 70)
    
    # Training loop
    loss_history = []
    best_loss = float('inf')
    train_start = time.time()
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(dataloader)
        loss_history.append(avg_loss)
        scheduler.step(avg_loss)
        
        # Print every 5 epochs
        if epoch % 5 == 0 or epoch == epochs - 1:
            elapsed = time.time() - train_start
            eta = elapsed / (epoch + 1) * (epochs - epoch - 1)
            print(f"Epoch {epoch:3d}/{epochs}: Loss={avg_loss:.6f} | "
                  f"LR={optimizer.param_groups[0]['lr']:.2e} | "
                  f"Time={elapsed:.0f}s | ETA={eta:.0f}s")
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), 'models/unet_thermal.pth')
    
    total_time = time.time() - train_start
    
    print("-" * 70)
    print(f"✓ Training complete in {total_time:.1f}s ({total_time/60:.1f}min)")
    print(f"  Best loss: {best_loss:.6f}")
    print(f"  Model saved: models/unet_thermal.pth")
    
    # Plot training curve
    plt.figure(figsize=(10, 5))
    plt.plot(loss_history, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('UNet Training Loss (Quick Analytical Model)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('training_curve_unet_quick.png', dpi=150, bbox_inches='tight')
    print(f"  Training curve: training_curve_unet_quick.png")
    
    return model, loss_history


if __name__ == "__main__":
    print("⚡ Quick UNet Training - Ready for Phase 1 Testing\n")
    
    model, history = train_quick(
        n_samples=200,    # Quick dataset
        epochs=50,        # Quick training
        batch_size=4,     # Small batch for CPU
        lr=1e-4
    )
    
    print("\n" + "=" * 70)
    print("✅ READY FOR PHASE 1!")
    print("=" * 70)
    print("Run thermal analysis on pic_programmer:")
    print("  python test_unet_pic_programmer.py")
    print("=" * 70)
