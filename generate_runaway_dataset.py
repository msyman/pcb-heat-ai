"""
Thermal Runaway Dataset Generator
Finds stability boundaries where FEM solver diverges (thermal runaway threshold)
"""

import numpy as np
import pickle
import time
from pathlib import Path
from data_generator import generate_synthetic_pcb
from thermal_simulator import simulate_heat_fem

def estimate_runaway_time(temp_grid, power, ambient=25.0):
    """
    Estimate time to thermal runaway using temperature gradient
    Based on Arrhenius equation: reaction_rate ∝ exp(-Ea/kT)
    
    Simplified model:
    - If T > 100°C: Runaway is imminent
    - Time = (T_critical - T_max) / heating_rate
    """
    T_max = temp_grid.max()
    T_critical = 150.0  # °C - typical FR4 glass transition temperature
    
    if T_max >= T_critical:
        return 0.0  # Instant runaway
    
    # Estimate heating rate based on power density
    # Higher power → faster temperature rise
    heating_rate = power * 0.5  # Simplified: 0.5°C/s per Watt
    
    time_to_runaway = (T_critical - T_max) / heating_rate if heating_rate > 0 else np.inf
    
    return max(0.1, min(time_to_runaway, 300.0))  # Clamp between 0.1s and 5min


def check_thermal_stability(temp_grid, power, max_safe_temp=100.0):
    """
    Determine if thermal state is stable
    
    Stability criteria:
    1. Max temperature < 100°C (safe margin below FR4 Tg ~150°C)
    2. No extreme temperature gradients (indicates hot spots)
    3. Power density below critical threshold
    
    Returns:
    - is_stable: Boolean
    - stability_score: Float 0-1 (0=runaway, 1=perfectly safe)
    """
    T_max = temp_grid.max()
    T_mean = temp_grid.mean()
    T_std = temp_grid.std()
    
    # Criteria 1: Absolute temperature
    temp_factor = 1.0 - min(T_max / max_safe_temp, 1.0)
    
    # Criteria 2: Temperature uniformity (lower std = more stable)
    uniformity_factor = 1.0 - min(T_std / 20.0, 1.0)  # Normalize to 20°C std
    
    # Criteria 3: Headroom (how close to critical)
    headroom = (max_safe_temp - T_max) / max_safe_temp
    headroom_factor = max(0.0, headroom)
    
    # Combined stability score
    stability_score = (0.5 * temp_factor + 0.3 * uniformity_factor + 0.2 * headroom_factor)
    
    # Binary stability: stable if temp < threshold and score > 0.5
    is_stable = (T_max < max_safe_temp) and (stability_score > 0.5)
    
    return is_stable, stability_score


def generate_stability_sweep(pcb_layout, power_range=(1.0, 10.0), n_steps=15):
    """
    Sweep power to find critical runaway threshold
    
    Returns list of (power, temp_grid, is_stable, stability_score, time_to_runaway)
    """
    results = []
    
    for power in np.linspace(power_range[0], power_range[1], n_steps):
        # Update component power
        pcb = pcb_layout.copy()
        if len(pcb['power_values']) > 0:
            pcb['power_values'][0] = power  # Focus on first component
        
        try:
            # Run FEM simulation with REDUCED convection (poor cooling scenario)
            # Normal: 10 W/m²·K, Reduced: 3 W/m²·K (enclosed, poor ventilation)
            temp_grid = simulate_heat_fem(pcb, resolution=30, convection_coeff=3.0)
            
            # Check stability
            is_stable, stability_score = check_thermal_stability(temp_grid, power)
            
            # Estimate time to runaway
            if is_stable:
                ttr = None  # Stable - no runaway
            else:
                ttr = estimate_runaway_time(temp_grid, power)
            
            results.append({
                'power': power,
                'temp_grid': temp_grid,
                'is_stable': is_stable,
                'stability_score': stability_score,
                'time_to_runaway': ttr,
                'T_max': temp_grid.max(),
                'T_mean': temp_grid.mean()
            })
            
        except Exception as e:
            # FEM diverged - definitely unstable!
            print(f"  FEM divergence at {power:.1f}W (runaway detected)")
            results.append({
                'power': power,
                'temp_grid': None,
                'is_stable': False,
                'stability_score': 0.0,
                'time_to_runaway': 0.0,  # Instant runaway
                'T_max': np.inf,
                'T_mean': np.inf
            })
            break  # Stop sweep - already in runaway
    
    return results


def generate_runaway_training_dataset(n_pcbs=100, 
                                      save_path='runaway_training_data.pkl',
                                      checkpoint_interval=25):
    """
    Generate dataset with stability boundary labels
    
    Strategy:
    - Generate diverse PCB layouts
    - For each, sweep power to find critical threshold
    - Label samples as stable/unstable with time-to-runaway
    
    Parameters:
    - n_pcbs: Number of different PCB configurations
    - save_path: Output file
    - checkpoint_interval: Save progress every N PCBs
    """
    print("=" * 70)
    print("🔥 Thermal Runaway Dataset Generation")
    print("=" * 70)
    print(f"Target: {n_pcbs} PCB configurations")
    print(f"Strategy: Power sweep to find stability boundaries")
    print(f"Resolution: 30×30 (fast FEM for dataset generation)")
    print()
    
    dataset = []
    start_time = time.time()
    
    for pcb_idx in range(n_pcbs):
        # Generate high-power PCB (single component for clear runaway behavior)
        # Use smaller component areas to create higher power density → more likely runaway
        pcb = generate_synthetic_pcb(
            n_components=1,
            seed=pcb_idx,
            add_ground_plane=np.random.choice([True, False])  # Vary cooling
        )
        
        # Force VERY small component area (extreme power density)
        pcb['component_areas'][0] = np.random.uniform(0.05, 0.15)  # 0.05-0.15 cm² (extreme!)
        
        # Ensure component has substantial power potential
        pcb['power_values'][0] = 10.0  # Will be varied in sweep (higher baseline)
        
        print(f"PCB {pcb_idx+1}/{n_pcbs}: Sweeping power...")
        
        # Extended power sweep to FORCE thermal runaway
        sweep_results = generate_stability_sweep(pcb, power_range=(5.0, 50.0), n_steps=15)
        
        # Find critical power (transition point)
        critical_power = None
        for i, result in enumerate(sweep_results):
            if not result['is_stable']:
                critical_power = result['power']
                print(f"  ✓ Critical threshold: {critical_power:.2f}W")
                break
        
        if critical_power is None:
            print(f"  ✓ Stable across full range (robust design)")
        
        # Extract training samples from sweep
        for result in sweep_results:
            if result['temp_grid'] is None:
                continue  # Skip diverged simulations
            
            # For each point in the grid, create training example
            resolution = result['temp_grid'].shape[0]
            for i in range(resolution):
                for j in range(resolution):
                    x_cm = i * pcb['board_size_cm'] / resolution
                    y_cm = j * pcb['board_size_cm'] / resolution
                    
                    # Input features: [x, y, power, cx, cy, (pad zeros for multi-component)]
                    input_vec = [x_cm / 10.0, y_cm / 10.0]  # Normalize to [0,1]
                    
                    # Add component features (up to 3 components)
                    for comp_idx in range(3):
                        if comp_idx < len(pcb['component_positions']):
                            cx, cy = pcb['component_positions'][comp_idx]
                            power = result['power'] if comp_idx == 0 else pcb['power_values'][comp_idx]
                            input_vec.extend([
                                power,
                                cx / pcb['grid_size'],
                                cy / pcb['grid_size']
                            ])
                        else:
                            input_vec.extend([0.0, 0.0, 0.0])
                    
                    # Output labels
                    temperature = result['temp_grid'][i, j]
                    is_stable = result['is_stable']
                    stability_score = result['stability_score']
                    time_to_runaway = result['time_to_runaway'] if result['time_to_runaway'] is not None else 999.0
                    
                    dataset.append({
                        'input': input_vec,
                        'temperature': temperature,
                        'is_stable': 1.0 if is_stable else 0.0,
                        'stability_score': stability_score,
                        'time_to_runaway': time_to_runaway,
                        'power': result['power'],
                        'critical_power': critical_power if critical_power else 999.0
                    })
        
        # Progress
        elapsed = time.time() - start_time
        rate = (pcb_idx + 1) / elapsed
        eta = (n_pcbs - pcb_idx - 1) / rate if rate > 0 else 0
        print(f"Progress: {pcb_idx+1}/{n_pcbs} | Samples: {len(dataset):,} | "
              f"Time: {elapsed:.1f}s | ETA: {eta:.1f}s")
        
        # Checkpoint
        if (pcb_idx + 1) % checkpoint_interval == 0:
            checkpoint_data = {
                'samples': dataset,
                'metadata': {
                    'n_pcbs_processed': pcb_idx + 1,
                    'total_samples': len(dataset),
                    'generation_time': elapsed
                }
            }
            checkpoint_path = f"{save_path}.checkpoint_{pcb_idx+1}"
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            print(f"  💾 Checkpoint saved: {checkpoint_path}")
    
    # Convert to arrays
    X = np.array([s['input'] for s in dataset], dtype=np.float32)
    y_temp = np.array([s['temperature'] for s in dataset], dtype=np.float32)
    y_stable = np.array([s['is_stable'] for s in dataset], dtype=np.float32)
    y_stability_score = np.array([s['stability_score'] for s in dataset], dtype=np.float32)
    y_ttr = np.array([s['time_to_runaway'] for s in dataset], dtype=np.float32)
    
    total_time = time.time() - start_time
    
    # Save final dataset
    final_data = {
        'X': X,
        'y_temperature': y_temp,
        'y_stable': y_stable,
        'y_stability_score': y_stability_score,
        'y_time_to_runaway': y_ttr,
        'metadata': {
            'n_pcbs': n_pcbs,
            'total_samples': len(X),
            'generation_time': total_time,
            'stable_samples': int(y_stable.sum()),
            'unstable_samples': int((1 - y_stable).sum()),
            'temp_range': (y_temp.min(), y_temp.max()),
            'stability_range': (y_stability_score.min(), y_stability_score.max())
        }
    }
    
    with open(save_path, 'wb') as f:
        pickle.dump(final_data, f)
    
    print("\n" + "=" * 70)
    print("✅ Runaway Dataset Generation Complete!")
    print("=" * 70)
    print(f"Total PCBs: {n_pcbs}")
    print(f"Total samples: {len(X):,}")
    print(f"  Stable: {int(y_stable.sum()):,} ({y_stable.mean()*100:.1f}%)")
    print(f"  Unstable: {int((1-y_stable).sum()):,} ({(1-y_stable.mean())*100:.1f}%)")
    print(f"Temperature range: {y_temp.min():.2f}°C - {y_temp.max():.2f}°C")
    print(f"Stability score range: {y_stability_score.min():.2f} - {y_stability_score.max():.2f}")
    print(f"Generation time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Saved to: {save_path}")
    print()
    
    return final_data


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate thermal runaway training dataset')
    parser.add_argument('--count', type=int, default=100, 
                       help='Number of PCB configurations to generate')
    parser.add_argument('--output', type=str, default='runaway_training_data.pkl',
                       help='Output file path')
    parser.add_argument('--quick', action='store_true',
                       help='Quick mode: 20 PCBs for testing')
    
    args = parser.parse_args()
    
    n_pcbs = 20 if args.quick else args.count
    
    print(f"🚀 {'Quick test' if args.quick else 'Production'} mode: {n_pcbs} PCBs")
    print()
    
    generate_runaway_training_dataset(
        n_pcbs=n_pcbs,
        save_path=args.output,
        checkpoint_interval=max(5, n_pcbs // 10)
    )
