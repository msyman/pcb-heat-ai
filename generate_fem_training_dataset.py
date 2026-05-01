"""
Module 3: FEM Training Dataset Generator
Generates large dataset of PCB configurations with FEM-computed temperatures
"""

import numpy as np
import pickle
import time
from pathlib import Path
from data_generator import generate_synthetic_pcb
from thermal_simulator import simulate_heat_fem

def generate_fem_training_dataset(n_samples: int = 1000,
                                  n_components_range: tuple = (1, 3),
                                  resolution: int = 50,
                                  save_path: str = 'fem_training_data.pkl',
                                  checkpoint_interval: int = 100):
    """
    Generate training dataset with FEM-computed ground truth
    
    Parameters:
    - n_samples: Number of PCB configurations to generate
    - n_components_range: (min, max) number of components per PCB
    - resolution: Grid resolution for FEM simulation
    - save_path: Path to save dataset
    - checkpoint_interval: Save checkpoint every N samples
    
    Returns:
    - Dictionary with 'X' (inputs) and 'y' (temperatures)
    """
    print(f"Generating {n_samples} FEM training samples...")
    print(f"Components per PCB: {n_components_range[0]}-{n_components_range[1]}")
    print(f"FEM resolution: {resolution}x{resolution}")
    print(f"Estimated time: ~{n_samples * 0.06:.1f} seconds ({n_samples * 0.06 / 60:.1f} minutes)")
    
    X_data = []  # Input features
    y_data = []  # Temperature outputs
    
    start_time = time.time()
    
    for i in range(n_samples):
        # Generate random PCB
        n_comp = np.random.randint(n_components_range[0], n_components_range[1] + 1)
        pcb = generate_synthetic_pcb(n_components=n_comp, seed=i)
        
        # Run FEM simulation
        try:
            temp_grid = simulate_heat_fem(pcb, resolution=resolution)
            
            # Extract training samples from this PCB
            # For each point on the grid, create a training example
            for row_idx in range(resolution):
                for col_idx in range(resolution):
                    # Position in cm
                    x_cm = row_idx * pcb['board_size_cm'] / resolution
                    y_cm = col_idx * pcb['board_size_cm'] / resolution
                    
                    # Build input vector: [x, y, power1, cx1, cy1, power2, cx2, cy2, power3, cx3, cy3]
                    # Normalize positions to [0, 1]
                    input_vec = [x_cm / 10.0, y_cm / 10.0]
                    
                    # Add up to 3 components (pad with zeros if fewer)
                    for comp_idx in range(3):
                        if comp_idx < len(pcb['component_positions']):
                            cx, cy = pcb['component_positions'][comp_idx]
                            power = pcb['power_values'][comp_idx]
                            # Normalize positions
                            input_vec.extend([
                                power,
                                cx / pcb['grid_size'],  # Normalize to [0, 1]
                                cy / pcb['grid_size']
                            ])
                        else:
                            # Padding for unused component slots
                            input_vec.extend([0.0, 0.0, 0.0])
                    
                    # Temperature at this point
                    temperature = temp_grid[row_idx, col_idx]
                    
                    X_data.append(input_vec)
                    y_data.append(temperature)
        
        except Exception as e:
            print(f"Warning: Failed to simulate PCB {i}: {e}")
            continue
        
        # Progress update
        if (i + 1) % 10 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            remaining = (n_samples - i - 1) / rate if rate > 0 else 0
            print(f"Progress: {i+1}/{n_samples} ({(i+1)/n_samples*100:.1f}%) | "
                  f"Time: {elapsed:.1f}s | ETA: {remaining:.1f}s | "
                  f"Samples: {len(X_data)}")
        
        # Save checkpoint
        if (i + 1) % checkpoint_interval == 0:
            checkpoint_path = f"{save_path}.checkpoint_{i+1}"
            dataset = {
                'X': np.array(X_data, dtype=np.float32),
                'y': np.array(y_data, dtype=np.float32),
                'metadata': {
                    'n_pcbs': i + 1,
                    'n_samples': len(X_data),
                    'resolution': resolution,
                    'n_components_range': n_components_range
                }
            }
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(dataset, f)
            print(f"  Checkpoint saved: {checkpoint_path}")
    
    # Convert to numpy arrays
    X = np.array(X_data, dtype=np.float32)
    y = np.array(y_data, dtype=np.float32)
    
    total_time = time.time() - start_time
    
    # Save final dataset
    dataset = {
        'X': X,
        'y': y,
        'metadata': {
            'n_pcbs': n_samples,
            'n_samples': len(X),
            'resolution': resolution,
            'n_components_range': n_components_range,
            'generation_time': total_time,
            'samples_per_pcb': len(X) / n_samples if n_samples > 0 else 0
        }
    }
    
    with open(save_path, 'wb') as f:
        pickle.dump(dataset, f)
    
    print(f"\n✅ Dataset generation complete!")
    print(f"  Total PCBs: {n_samples}")
    print(f"  Total training samples: {len(X):,}")
    print(f"  Input shape: {X.shape}")
    print(f"  Output shape: {y.shape}")
    print(f"  Generation time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"  Average per PCB: {total_time/n_samples:.2f}s")
    print(f"  Saved to: {save_path}")
    
    # Statistics
    print(f"\n📊 Dataset Statistics:")
    print(f"  Temperature range: {y.min():.2f}°C - {y.max():.2f}°C")
    print(f"  Mean temperature: {y.mean():.2f}°C")
    print(f"  Std deviation: {y.std():.2f}°C")
    
    return dataset


def load_fem_dataset(path: str = 'fem_training_data.pkl'):
    """Load saved FEM training dataset"""
    with open(path, 'rb') as f:
        dataset = pickle.load(f)
    
    print(f"Loaded dataset from {path}")
    print(f"  Training samples: {len(dataset['X']):,}")
    print(f"  Input features: {dataset['X'].shape[1]}")
    print(f"  Temperature range: {dataset['y'].min():.2f}°C - {dataset['y'].max():.2f}°C")
    
    return dataset


def generate_quick_dataset(n_samples: int = 100, resolution: int = 30):
    """
    Generate a smaller dataset quickly for testing
    Lower resolution = faster generation
    """
    print(f"Generating quick test dataset ({n_samples} samples, {resolution}x{resolution} resolution)...")
    return generate_fem_training_dataset(
        n_samples=n_samples,
        resolution=resolution,
        save_path='fem_training_data_quick.pkl',
        checkpoint_interval=25
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate FEM training dataset')
    parser.add_argument('--samples', type=int, default=1000, help='Number of PCB samples')
    parser.add_argument('--resolution', type=int, default=50, help='FEM grid resolution')
    parser.add_argument('--quick', action='store_true', help='Quick test mode (100 samples, 30x30)')
    parser.add_argument('--output', type=str, default='fem_training_data.pkl', help='Output file path')
    
    args = parser.parse_args()
    
    if args.quick:
        print("🚀 Quick test mode")
        generate_quick_dataset(n_samples=100, resolution=30)
    else:
        print(f"🚀 Production mode: {args.samples} samples")
        generate_fem_training_dataset(
            n_samples=args.samples,
            resolution=args.resolution,
            save_path=args.output,
            checkpoint_interval=max(10, args.samples // 10)
        )
