"""
Train UNet on image-based PCB thermal data
Generates synthetic PCBs with FEM ground truth for image-to-image learning
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
from models.unet_v2 import RunawayNetV2
from data_generator import generate_synthetic_pcb
from thermal_simulator import simulate_heat_fem
from kicad_parser import _create_power_map
from PIL import Image, ImageDraw

class PCBThermalDataset(Dataset):
    """
    Dataset of synthetic PCBs with thermal ground truth
    Each sample: (copper_map, power_map) -> temperature_map
    """
    def __init__(self, n_samples=1000, resolution=256, device='cpu'):
        self.n_samples = n_samples
        self.resolution = resolution
        self.device = device
        self.samples = []
        
        print(f"Generating {n_samples} synthetic PCB training samples...")
        start = time.time()
        
        for i in range(n_samples):
            try:
                # Generate random PCB
                n_comp = np.random.randint(1, 6)  # 1-5 components
                pcb = generate_synthetic_pcb(n_components=n_comp, seed=i)
                
                # Create copper map (simplified - random traces + pads)
                copper_map = self._create_copper_map(pcb)
                
                # Create power map
                power_map = self._create_power_map_from_pcb(pcb)
                
                # Simulate thermal ground truth using FEM
                temp_map = simulate_heat_fem(pcb, resolution=resolution)
                
                # Convert to tensors
                copper_tensor = torch.tensor(copper_map, dtype=torch.float32)
                power_tensor = torch.tensor(power_map, dtype=torch.float32)
                temp_tensor = torch.tensor(temp_map, dtype=torch.float32)
                
                self.samples.append((copper_tensor, power_tensor, temp_tensor))
                
                if (i + 1) % 50 == 0:
                    elapsed = time.time() - start
                    rate = (i + 1) / elapsed
                    eta = (n_samples - i - 1) / rate
                    print(f"  {i+1}/{n_samples} ({(i+1)/n_samples*100:.1f}%) | "
                          f"ETA: {eta:.1f}s")
                          
            except Exception as e:
                print(f"Warning: Failed to generate sample {i}: {e}")
                continue
        
        elapsed = time.time() - start
        print(f"✓ Generated {len(self.samples)} samples in {elapsed:.1f}s")
    
    def _create_copper_map(self, pcb):
        """Create simplified copper layer (components as circular pads)"""
        img = Image.new('L', (self.resolution, self.resolution), 0)
        draw = ImageDraw.Draw(img)
        
        # Scale factor from PCB grid to image pixels
        scale = self.resolution / pcb['grid_size']
        
        # Draw component pads
        for cx, cy in pcb['component_positions']:
            x_px = int(cx * scale)
            y_px = int(cy * scale)
            radius = int(3 * scale)  # 3 grid units = pad size
            
            draw.ellipse([x_px - radius, y_px - radius, 
                         x_px + radius, y_px + radius], fill=255)
        
        # Add some random traces (simplified)
        for _ in range(len(pcb['component_positions']) * 2):
            x1 = np.random.randint(0, self.resolution)
            y1 = np.random.randint(0, self.resolution)
            x2 = np.random.randint(0, self.resolution)
            y2 = np.random.randint(0, self.resolution)
            draw.line([x1, y1, x2, y2], fill=128, width=2)
        
        return np.array(img, dtype=np.float32) / 255.0
    
    def _create_power_map_from_pcb(self, pcb):
        """Create power density map"""
        power_map = np.zeros((self.resolution, self.resolution), dtype=np.float32)
        scale = self.resolution / pcb['grid_size']
        
        for (cx, cy), power in zip(pcb['component_positions'], pcb['power_values']):
            x_px = int(cx * scale)
            y_px = int(cy * scale)
            radius = int(3 * scale)
            
            # Distribute power over component area
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    if dx*dx + dy*dy <= radius*radius:
                        px = np.clip(x_px + dx, 0, self.resolution - 1)
                        py = np.clip(y_px + dy, 0, self.resolution - 1)
                        power_map[py, px] += power / (np.pi * radius * radius)
        
        return power_map
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        copper, power, temp = self.samples[idx]
        # Stack copper and power as 2-channel input
        input_tensor = torch.stack([copper, power])  # [2, H, W]
        return input_tensor, temp.unsqueeze(0)  # [2, H, W], [1, H, W]


def train_unet_model(n_samples=1000,
                    resolution=256,
                    epochs=100,
                    batch_size=8,
                    learning_rate=1e-4,
                    model_save_path='models/unet_thermal.pth',
                    device=None):
    """
    Train UNet on synthetic PCB thermal data
    
    Args:
        n_samples: Number of training samples to generate
        resolution: Image resolution (256×256)
        epochs: Training epochs
        batch_size: Batch size for training
        learning_rate: AdamW learning rate
        model_save_path: Where to save trained model
        device: 'cuda' or 'cpu' (auto-detect if None)
    """
    print("=" * 70)
    print("🔥 Training UNet for PCB Thermal Prediction")
    print("=" * 70)
    
    # Device configuration
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    
    # Generate dataset
    print(f"\n📊 Dataset Configuration:")
    print(f"  Samples: {n_samples}")
    print(f"  Resolution: {resolution}×{resolution}")
    print(f"  Input: 2 channels (copper + power)")
    print(f"  Output: 1 channel (temperature)")
    print()
    
    dataset = PCBThermalDataset(n_samples=n_samples, resolution=resolution)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    # Create model
    print(f"\n🧠 Model Architecture:")
    model = RunawayNetV2().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model: U-Net with skip connections")
    print(f"  Parameters: {total_params:,}")
    print(f"  Input: [B, 2, 256, 256]")
    print(f"  Output: [B, 1, 256, 256]")
    print()
    
    # Training setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    print(f"🚀 Training Configuration:")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Optimizer: AdamW")
    print(f"  Loss: MSE")
    print()
    
    # Training loop
    loss_history = []
    best_loss = float('inf')
    
    print("Training started...")
    print("-" * 70)
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        # Average loss for epoch
        avg_loss = epoch_loss / len(dataloader)
        loss_history.append(avg_loss)
        
        # Learning rate scheduling
        scheduler.step(avg_loss)
        
        # Print progress
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch:3d}/{epochs}: Loss = {avg_loss:.6f} | "
                  f"LR = {optimizer.param_groups[0]['lr']:.2e}")
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), model_save_path)
            if epoch % 20 == 0:
                print(f"  → Saved best model (loss: {best_loss:.6f})")
    
    print("-" * 70)
    print(f"✓ Training complete!")
    print(f"  Final loss: {loss_history[-1]:.6f}")
    print(f"  Best loss: {best_loss:.6f}")
    print(f"  Model saved: {model_save_path}")
    
    # Plot training curve
    plt.figure(figsize=(10, 5))
    plt.plot(loss_history)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('UNet Training Loss')
    plt.grid(True)
    plt.yscale('log')
    plt.savefig('training_curve_unet.png', dpi=150, bbox_inches='tight')
    print(f"  Training curve saved: training_curve_unet.png")
    
    return model, loss_history


if __name__ == "__main__":
    # Quick training run
    print("Starting UNet training with default parameters...")
    print("For faster testing, using small dataset. Increase n_samples for production.\n")
    
    model, history = train_unet_model(
        n_samples=200,      # Start small for testing (increase to 2000+ for production)
        resolution=256,
        epochs=50,          # Quick training (increase to 200+ for production)
        batch_size=4,       # Small batch for CPU (increase to 16+ on GPU)
        learning_rate=1e-4
    )
    
    print("\n✓ Done! Model ready for inference.")
    print("  To test: python test_unet_inference.py")
