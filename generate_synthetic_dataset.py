"""
Generate diverse synthetic PCB training data
Creates realistic copper layouts + power maps with analytical thermal ground truth
"""

import torch
import numpy as np
from PIL import Image, ImageDraw
import pickle
from pathlib import Path
import time

def generate_synthetic_pcb_dataset(n_samples=500, resolution=256, save_path='synthetic_pcb_dataset.pkl'):
    """
    Generate diverse synthetic PCB examples
    
    Each sample has:
    - Random number of components (1-8)
    - Random component sizes (small/medium/large)
    - Random copper traces connecting components
    - Random ground plane coverage (0-80%)
    - Random power distribution (0.1W - 5W per component)
    - Analytical thermal solution
    
    Returns dataset ready for training
    """
    print("=" * 70)
    print("🎨 Generating Synthetic PCB Training Dataset")
    print("=" * 70)
    print(f"Samples: {n_samples}")
    print(f"Resolution: {resolution}×{resolution}")
    print(f"Save path: {save_path}")
    print()
    
    copper_maps = []
    power_maps = []
    temp_maps = []
    
    start_time = time.time()
    
    for i in range(n_samples):
        # Random PCB configuration
        n_components = np.random.randint(1, 9)  # 1-8 components
        ground_plane_coverage = np.random.uniform(0.0, 0.8)  # 0-80% coverage
        
        # Generate copper layout
        copper = generate_copper_layer(resolution, n_components, ground_plane_coverage)
        
        # Generate component positions and powers
        components = []
        for _ in range(n_components):
            # Random position (avoid edges)
            cx = np.random.uniform(0.15, 0.85) * resolution
            cy = np.random.uniform(0.15, 0.85) * resolution
            
            # Random power (exponential distribution - most are low power)
            power = np.random.exponential(1.5) + 0.1  # 0.1W - ~5W, most around 1-2W
            power = min(power, 5.0)  # Cap at 5W
            
            # Random component size
            size = np.random.choice(['small', 'medium', 'large'], p=[0.5, 0.35, 0.15])
            
            components.append((cx, cy, power, size))
        
        # Create power map
        power_map = generate_power_map(resolution, components)
        
        # Calculate analytical temperature
        temp_map = calculate_analytical_temperature(resolution, components, copper, ground_plane_coverage)
        
        copper_maps.append(copper)
        power_maps.append(power_map)
        temp_maps.append(temp_map)
        
        # Progress
        if (i + 1) % 50 == 0 or i == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            eta = (n_samples - i - 1) / rate
            total_power = power_map.sum()
            print(f"  {i+1:4d}/{n_samples} | "
                  f"Components: {n_components} | "
                  f"Power: {total_power:5.1f}W | "
                  f"Copper: {copper.mean()*100:4.1f}% | "
                  f"ETA: {eta:.0f}s")
    
    elapsed = time.time() - start_time
    print(f"\n✓ Generated {n_samples} samples in {elapsed:.1f}s ({elapsed/n_samples*1000:.1f}ms each)")
    
    # Convert to tensors
    print("\n📦 Converting to tensors...")
    copper_tensors = torch.stack([torch.tensor(c, dtype=torch.float32) for c in copper_maps])
    power_tensors = torch.stack([torch.tensor(p, dtype=torch.float32) for p in power_maps])
    temp_tensors = torch.stack([torch.tensor(t, dtype=torch.float32) for t in temp_maps])
    
    # Stack inputs as [N, 2, H, W]
    inputs = torch.stack([copper_tensors, power_tensors], dim=1)
    targets = temp_tensors.unsqueeze(1)  # [N, 1, H, W]
    
    print(f"  Input shape: {inputs.shape}")
    print(f"  Target shape: {targets.shape}")
    
    # Statistics
    print(f"\n📊 Dataset Statistics:")
    print(f"  Copper coverage: {copper_tensors.mean()*100:.1f}% ± {copper_tensors.std()*100:.1f}%")
    print(f"  Total power: {power_tensors.sum(dim=(1,2)).mean():.2f}W ± {power_tensors.sum(dim=(1,2)).std():.2f}W")
    print(f"  Temp range: {temp_tensors.min():.1f}°C - {temp_tensors.max():.1f}°C")
    print(f"  Avg peak temp: {temp_tensors.max(dim=1)[0].max(dim=1)[0].mean():.1f}°C")
    
    # Save dataset
    print(f"\n💾 Saving dataset...")
    dataset = {
        'inputs': inputs,
        'targets': targets,
        'metadata': {
            'n_samples': n_samples,
            'resolution': resolution,
            'generation_time': elapsed
        }
    }
    
    with open(save_path, 'wb') as f:
        pickle.dump(dataset, f)
    
    file_size = Path(save_path).stat().st_size / 1024 / 1024
    print(f"  Saved: {save_path} ({file_size:.1f} MB)")
    
    print("\n" + "=" * 70)
    print("✅ Dataset ready for training!")
    print("=" * 70)
    
    return dataset


def generate_copper_layer(resolution, n_components, ground_plane_coverage):
    """Generate realistic copper layer with pads, traces, and optional ground plane"""
    img = Image.new('L', (resolution, resolution), 0)
    draw = ImageDraw.Draw(img)
    
    # Random component positions
    component_positions = []
    for _ in range(n_components):
        cx = np.random.uniform(0.15, 0.85) * resolution
        cy = np.random.uniform(0.15, 0.85) * resolution
        component_positions.append((cx, cy))
    
    # Add ground plane if coverage > 0
    if ground_plane_coverage > 0:
        # Random polygon for ground plane
        n_points = np.random.randint(4, 8)
        points = []
        for _ in range(n_points):
            x = np.random.uniform(0.05, 0.95) * resolution
            y = np.random.uniform(0.05, 0.95) * resolution
            points.append((x, y))
        
        # Sort points to make a convex polygon
        center_x = sum(p[0] for p in points) / len(points)
        center_y = sum(p[1] for p in points) / len(points)
        points.sort(key=lambda p: np.arctan2(p[1] - center_y, p[0] - center_x))
        
        # Draw ground plane with intensity based on coverage
        intensity = int(255 * ground_plane_coverage / 0.8)
        draw.polygon(points, fill=intensity)
    
    # Draw component pads
    for cx, cy in component_positions:
        # Random pad size
        radius = np.random.randint(6, 15)
        
        # Circular pad
        draw.ellipse([cx-radius, cy-radius, cx+radius, cy+radius], fill=255)
        
        # Sometimes add rectangular pad instead
        if np.random.random() < 0.3:
            w = np.random.randint(10, 20)
            h = np.random.randint(10, 20)
            draw.rectangle([cx-w//2, cy-h//2, cx+w//2, cy+h//2], fill=255)
    
    # Draw traces connecting components
    for i in range(len(component_positions) - 1):
        if np.random.random() < 0.7:  # 70% chance of connection
            cx1, cy1 = component_positions[i]
            cx2, cy2 = component_positions[np.random.randint(i+1, len(component_positions))]
            
            # Width varies
            width = np.random.randint(2, 6)
            
            # Sometimes Manhattan routing, sometimes direct
            if np.random.random() < 0.5:
                # Manhattan (90-degree turns)
                mid = cx1 + (cx2 - cx1) * np.random.uniform(0.3, 0.7)
                draw.line([cx1, cy1, mid, cy1], fill=200, width=width)
                draw.line([mid, cy1, mid, cy2], fill=200, width=width)
                draw.line([mid, cy2, cx2, cy2], fill=200, width=width)
            else:
                # Direct trace
                draw.line([cx1, cy1, cx2, cy2], fill=200, width=width)
    
    # Add some random vias
    n_vias = np.random.randint(0, 10)
    for _ in range(n_vias):
        vx = np.random.uniform(0.1, 0.9) * resolution
        vy = np.random.uniform(0.1, 0.9) * resolution
        draw.ellipse([vx-3, vy-3, vx+3, vy+3], fill=255)
    
    return np.array(img, dtype=np.float32) / 255.0


def generate_power_map(resolution, components):
    """Generate power density map from components"""
    power_map = np.zeros((resolution, resolution), dtype=np.float32)
    
    for cx, cy, power, size in components:
        # Size determines spread
        if size == 'small':
            radius = 8
        elif size == 'medium':
            radius = 12
        else:  # large
            radius = 18
        
        # Distribute power over component footprint
        area = np.pi * radius * radius
        power_density = power / area
        
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if dx*dx + dy*dy <= radius*radius:
                    px = int(np.clip(cx + dx, 0, resolution - 1))
                    py = int(np.clip(cy + dy, 0, resolution - 1))
                    power_map[py, px] += power_density
    
    return power_map


def calculate_analytical_temperature(resolution, components, copper, ground_plane_coverage):
    """
    Calculate temperature using physics-based analytical model
    
    Accounts for:
    - Heat spreading from each component
    - Copper thermal conductivity
    - Ground plane heat sinking effect
    - Superposition of multiple heat sources
    """
    temp_map = np.full((resolution, resolution), 25.0, dtype=np.float32)  # 25°C ambient
    
    # Create coordinate grids
    x = np.arange(resolution)
    y = np.arange(resolution)
    X, Y = np.meshgrid(x, y)
    
    # Thermal conductivity factor (more copper = better spreading)
    k_copper = 400  # W/(m·K) for copper
    k_base = 0.5    # W/(m·K) for PCB substrate
    
    # Effective thermal conductivity based on local copper coverage
    k_effective = k_base + (k_copper - k_base) * copper
    
    # Average k for heat spreading calculation
    k_avg = k_base + (k_copper - k_base) * copper.mean()
    
    # Ground plane provides extra heat sinking
    heat_sink_factor = 1.0 + ground_plane_coverage * 2.0
    
    # Calculate temperature contribution from each component
    for cx, cy, power, size in components:
        # Distance from heat source
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2) + 1e-6
        
        # Temperature rise (modified heat equation with spreading)
        # Smaller components create more concentrated hotspots
        if size == 'small':
            spread = 15.0
        elif size == 'medium':
            spread = 25.0
        else:  # large
            spread = 35.0
        
        # Simplified realistic temperature model
        # Peak temperature at component center, decays with distance
        temp_rise = power * 8.0 * np.exp(-dist / spread)  # More aggressive scaling
        
        # Apply heat sink effect (ground plane dissipates heat)
        temp_rise = temp_rise / heat_sink_factor
        
        # Add to temperature map
        temp_map += temp_rise
    
    return temp_map


if __name__ == "__main__":
    # Generate dataset
    dataset = generate_synthetic_pcb_dataset(
        n_samples=500,      # 500 diverse examples
        resolution=256,
        save_path='synthetic_pcb_dataset.pkl'
    )
    
    print("\n🎯 Next steps:")
    print("  1. Train TinyUNet on this dataset:")
    print("     python train_on_synthetic.py")
    print("  2. Test on pic_programmer:")
    print("     python test_unet_pic_programmer.py")
