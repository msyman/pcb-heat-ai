"""
Image-Based Data Generator for U-Net Training (Version 2)

Generates training data in image format:
Input: (copper_map [256, 256], power_map [256, 256])
Output: temperature_map [256, 256]

Uses existing FEM solver for ground truth thermal simulations.
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Dict, List, Tuple
import time
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

# Import existing modules
from data_generator import generate_synthetic_pcb, draw_copper_polygon, draw_line
from thermal_simulator import simulate_heat_fem
from PIL import Image


def create_power_density_map(component_positions: List[Tuple[int, int]],
                            power_values: List[float],
                            component_areas: List[float],
                            grid_size: int = 256,
                            board_size_cm: float = 10.0) -> np.ndarray:
    """
    Convert component list to spatial power density map
    
    Args:
        component_positions: List of (x, y) in grid coordinates
        power_values: List of power in Watts
        component_areas: List of component areas in cm²
        grid_size: Resolution (256x256)
        board_size_cm: Physical board size
    
    Returns:
        power_map: [grid_size, grid_size] array of power density (W/m²)
    """
    power_map = np.zeros((grid_size, grid_size))
    
    for (cx, cy), power, area_cm2 in zip(component_positions, power_values, component_areas):
        if power <= 0:
            continue
        
        # Convert component area to grid cells
        # area_cm² → area_cells²
        area_cells = int(np.sqrt(area_cm2) / board_size_cm * grid_size)
        area_cells = max(2, area_cells)  # Minimum 2x2 cells
        
        # Power density per cell (W/cell)
        total_cells = (2 * area_cells + 1) ** 2
        power_per_cell = power / total_cells
        
        # Convert to W/m²
        cell_size_m = board_size_cm / 100 / grid_size
        cell_area_m2 = cell_size_m ** 2
        power_density = power_per_cell / cell_area_m2
        
        # Distribute power over component footprint
        for di in range(-area_cells, area_cells + 1):
            for dj in range(-area_cells, area_cells + 1):
                x = cx + di
                y = cy + dj
                
                if 0 <= x < grid_size and 0 <= y < grid_size:
                    power_map[y, x] += power_density
    
    return power_map


def generate_image_sample(seed: int = None, 
                         grid_size: int = 256,
                         n_components: int = None) -> Dict:
    """
    Generate one training sample in image format
    
    Returns:
        dict with keys:
            'copper_map': [256, 256] binary array
            'power_map': [256, 256] power density array (W/m²)
            'temperature_map': [256, 256] temperature array (°C)
            'metadata': dict with PCB info
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate random PCB
    if n_components is None:
        n_components = np.random.randint(1, 6)  # 1-5 components
    
    pcb = generate_synthetic_pcb(
        n_components=n_components,
        grid_size=grid_size,
        seed=seed,
        add_ground_plane=np.random.choice([True, False], p=[0.7, 0.3])
    )
    
    # Resize copper map if needed
    if pcb['copper_grid'].shape[0] != grid_size:
        copper_map = np.array(Image.fromarray(
            (pcb['copper_grid'] * 255).astype(np.uint8)
        ).resize((grid_size, grid_size), Image.Resampling.NEAREST)) / 255.0
    else:
        copper_map = pcb['copper_grid']
    
    # Create power density map
    power_map = create_power_density_map(
        pcb['component_positions'],
        pcb['power_values'],
        pcb['component_areas'],
        grid_size=grid_size,
        board_size_cm=pcb['board_size_cm']
    )
    
    # Run FEM simulation for ground truth
    try:
        temperature_map = simulate_heat_fem(
            pcb, 
            resolution=grid_size,
            ambient_temp=25.0,
            convection_coeff=10.0
        )
    except Exception as e:
        # Fallback to analytical if FEM fails
        print(f"Warning: FEM failed (seed={seed}), using analytical: {e}")
        from thermal_simulator import simulate_heat_analytical
        temperature_map = simulate_heat_analytical(pcb, resolution=grid_size)
    
    return {
        'copper_map': copper_map.astype(np.float32),
        'power_map': power_map.astype(np.float32),
        'temperature_map': temperature_map.astype(np.float32),
        'metadata': {
            'seed': seed,
            'n_components': len(pcb['component_positions']),
            'total_power_w': sum(pcb['power_values']),
            'copper_coverage': float(copper_map.mean()),
            'max_temp': float(temperature_map.max()),
            'mean_temp': float(temperature_map.mean())
        }
    }


def generate_batch_parallel(n_samples: int,
                           grid_size: int = 256,
                           n_workers: int = None,
                           checkpoint_interval: int = 1000) -> List[Dict]:
    """
    Generate dataset using multiprocessing
    
    Args:
        n_samples: Total number of samples
        grid_size: Resolution (256x256)
        n_workers: Number of parallel workers (default: CPU count)
        checkpoint_interval: Save checkpoint every N samples
    
    Returns:
        List of training samples
    """
    if n_workers is None:
        n_workers = max(1, cpu_count() - 1)
    
    print(f"Generating {n_samples} samples using {n_workers} workers...")
    
    dataset = []
    
    # Generate in batches to allow checkpointing
    for batch_start in range(0, n_samples, checkpoint_interval):
        batch_end = min(batch_start + checkpoint_interval, n_samples)
        batch_size = batch_end - batch_start
        
        print(f"\nBatch {batch_start}-{batch_end} ({batch_size} samples)")
        
        # Parallel generation
        with Pool(n_workers) as pool:
            seeds = range(batch_start, batch_end)
            batch_samples = list(tqdm(
                pool.imap(generate_image_sample, seeds),
                total=batch_size,
                desc=f"Generating samples"
            ))
        
        dataset.extend(batch_samples)
        
        # Save checkpoint
        checkpoint_path = f'image_dataset_v2.pkl.checkpoint_{batch_end}'
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(dataset, f)
        print(f"✓ Checkpoint saved: {checkpoint_path} ({len(dataset)} samples)")
    
    return dataset


def load_checkpoint(checkpoint_path: str) -> List[Dict]:
    """Load dataset from checkpoint file"""
    with open(checkpoint_path, 'rb') as f:
        return pickle.load(f)


def visualize_samples(dataset: List[Dict], n_samples: int = 5, save_path: str = None):
    """
    Visualize random samples from dataset
    """
    import matplotlib.pyplot as plt
    
    indices = np.random.choice(len(dataset), min(n_samples, len(dataset)), replace=False)
    
    fig, axes = plt.subplots(n_samples, 3, figsize=(15, 5 * n_samples))
    
    for idx, sample_idx in enumerate(indices):
        sample = dataset[sample_idx]
        
        # Copper map
        ax = axes[idx, 0] if n_samples > 1 else axes[0]
        ax.imshow(sample['copper_map'], cmap='copper', origin='lower')
        ax.set_title(f"Sample {sample_idx}: Copper Layer\n"
                    f"Coverage: {sample['metadata']['copper_coverage']*100:.1f}%")
        ax.axis('off')
        
        # Power map
        ax = axes[idx, 1] if n_samples > 1 else axes[1]
        im = ax.imshow(sample['power_map'], cmap='hot', origin='lower')
        ax.set_title(f"Power Density\n"
                    f"Total: {sample['metadata']['total_power_w']:.1f}W")
        plt.colorbar(im, ax=ax, label='W/m²', fraction=0.046)
        ax.axis('off')
        
        # Temperature map
        ax = axes[idx, 2] if n_samples > 1 else axes[2]
        im = ax.imshow(sample['temperature_map'], cmap='jet', origin='lower',
                      vmin=25, vmax=sample['temperature_map'].max())
        ax.set_title(f"Temperature (Ground Truth)\n"
                    f"Max: {sample['metadata']['max_temp']:.1f}°C")
        plt.colorbar(im, ax=ax, label='°C', fraction=0.046)
        ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()


def dataset_statistics(dataset: List[Dict]):
    """Print dataset statistics"""
    n_samples = len(dataset)
    
    total_powers = [s['metadata']['total_power_w'] for s in dataset]
    max_temps = [s['metadata']['max_temp'] for s in dataset]
    n_components = [s['metadata']['n_components'] for s in dataset]
    copper_coverage = [s['metadata']['copper_coverage'] for s in dataset]
    
    print("\n" + "=" * 60)
    print("Dataset Statistics")
    print("=" * 60)
    print(f"Total samples: {n_samples:,}")
    print(f"\nPower distribution:")
    print(f"  Mean: {np.mean(total_powers):.2f}W ± {np.std(total_powers):.2f}W")
    print(f"  Range: [{np.min(total_powers):.2f}, {np.max(total_powers):.2f}]W")
    print(f"\nTemperature distribution:")
    print(f"  Mean max temp: {np.mean(max_temps):.1f}°C ± {np.std(max_temps):.1f}°C")
    print(f"  Range: [{np.min(max_temps):.1f}, {np.max(max_temps):.1f}]°C")
    print(f"\nComponents per PCB:")
    print(f"  Mean: {np.mean(n_components):.1f} ± {np.std(n_components):.1f}")
    print(f"  Range: [{np.min(n_components)}, {np.max(n_components)}]")
    print(f"\nCopper coverage:")
    print(f"  Mean: {np.mean(copper_coverage)*100:.1f}% ± {np.std(copper_coverage)*100:.1f}%")
    print(f"  Range: [{np.min(copper_coverage)*100:.1f}%, {np.max(copper_coverage)*100:.1f}%]")
    print("=" * 60)


if __name__ == "__main__":
    """
    Generate image-based training dataset
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate image-based thermal dataset')
    parser.add_argument('--n_samples', type=int, default=1000,
                       help='Number of samples to generate (default: 1000)')
    parser.add_argument('--grid_size', type=int, default=256,
                       help='Grid resolution (default: 256)')
    parser.add_argument('--n_workers', type=int, default=None,
                       help='Number of parallel workers (default: CPU count - 1)')
    parser.add_argument('--checkpoint_interval', type=int, default=1000,
                       help='Save checkpoint every N samples (default: 1000)')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualize sample data')
    parser.add_argument('--quick_test', action='store_true',
                       help='Quick test with 10 samples')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Image-Based Data Generator V2")
    print("=" * 60)
    
    if args.quick_test:
        print("\n🚀 Quick test mode (10 samples, single-threaded)")
        args.n_samples = 10
        args.n_workers = 1
    
    # Generate dataset
    start_time = time.time()
    
    dataset = generate_batch_parallel(
        n_samples=args.n_samples,
        grid_size=args.grid_size,
        n_workers=args.n_workers,
        checkpoint_interval=args.checkpoint_interval
    )
    
    elapsed = time.time() - start_time
    
    # Statistics
    dataset_statistics(dataset)
    
    print(f"\n⏱️  Generation time: {elapsed:.1f}s ({elapsed/len(dataset):.2f}s per sample)")
    print(f"💾 Dataset size: ~{len(dataset) * 256 * 256 * 3 * 4 / 1e6:.1f} MB")
    
    # Visualize
    if args.visualize:
        print("\n📊 Creating visualization...")
        visualize_samples(dataset, n_samples=5, 
                         save_path='image_dataset_v2_samples.png')
    
    # Save final dataset
    output_path = 'image_dataset_v2.pkl'
    with open(output_path, 'wb') as f:
        pickle.dump(dataset, f)
    
    print(f"\n✅ Dataset saved to: {output_path}")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Upload dataset to Google Colab")
    print("  2. Run train_v2.py to train U-Net model")
    print("  3. Download trained model (heat_model_v2.pth)")
    print("=" * 60)
