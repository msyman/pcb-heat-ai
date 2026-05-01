"""
Module 2: Thermal Simulator
Supports both analytical and FEM-based thermal simulation
"""

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from typing import Dict, Tuple

def analytical_temp_grid(cx: float, cy: float, power: float, 
                        grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    """
    Vectorized analytical temperature calculation
    Uses exponential decay model: T = P * exp(-dist * decay_factor)
    
    Parameters:
    - cx, cy: Component position (0-100 grid coords)
    - power: Power in Watts
    - grid_x, grid_y: Meshgrid of positions
    
    Returns:
    - temperature_grid: 2D array of temperatures
    """
    dist = np.sqrt((grid_x - cx)**2 + (grid_y - cy)**2)
    return power * np.exp(-dist * 0.5) * 10  # Decay factor 0.5, scale 10


def simulate_heat_analytical(pcb_layout: Dict, resolution: int = 100) -> np.ndarray:
    """
    Fast analytical simulation (simplified physics)
    Good for: Quick previews, sanity checks
    
    Parameters:
    - pcb_layout: Dict from data_generator.py
    - resolution: Grid resolution
    
    Returns:
    - temperature_grid: 2D array of temperatures (°C)
    """
    grid_size = pcb_layout['grid_size']
    
    # Create coordinate grids
    x = np.linspace(0, grid_size, resolution)
    y = np.linspace(0, grid_size, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Start at ambient temperature
    temp_grid = np.ones((resolution, resolution)) * 25.0  # 25°C ambient
    
    # Sum contributions from all components
    for (cx, cy), power in zip(pcb_layout['component_positions'], 
                                pcb_layout['power_values']):
        # Scale component position to resolution
        cx_scaled = cx * resolution / grid_size
        cy_scaled = cy * resolution / grid_size
        
        temp_contribution = analytical_temp_grid(cx_scaled, cy_scaled, power, X, Y)
        temp_grid += temp_contribution
    
    # Boost heat dissipation on copper areas (crude approximation)
    # Copper conducts heat better → slightly lower temps
    copper_scaled = np.array(Image.fromarray(pcb_layout['copper_grid']).resize(
        (resolution, resolution))) / 255.0 if resolution != grid_size else pcb_layout['copper_grid']
    
    # Copper slightly reduces local temperature (better heat spreading)
    temp_grid *= (1 - copper_scaled * 0.1)  # 10% reduction on copper
    
    return temp_grid


def simulate_heat_fem(pcb_layout: Dict, 
                     resolution: int = 100,
                     copper_conductivity: float = 400.0,
                     fr4_conductivity: float = 0.3,
                     ambient_temp: float = 25.0,
                     convection_coeff: float = 10.0) -> np.ndarray:
    """
    High-accuracy FEM simulation using finite difference method
    Solves steady-state 2D heat equation: ∇²T = -Q/k
    
    Parameters:
    - pcb_layout: Dict from data_generator.py
    - resolution: Grid resolution (higher = more accurate but slower)
    - copper_conductivity: Thermal conductivity of copper in W/(m·K)
    - fr4_conductivity: Thermal conductivity of FR4 substrate in W/(m·K)
    - ambient_temp: Boundary temperature in °C
    
    Returns:
    - temperature_grid: 2D array of temperatures (°C)
    """
    n = resolution
    board_size_m = pcb_layout['board_size_cm'] / 100  # Convert cm to m
    dx = board_size_m / (n - 1)  # Grid spacing in meters
    
    # Scale copper grid to simulation resolution
    if resolution != pcb_layout['grid_size']:
        from PIL import Image
        copper_scaled = np.array(Image.fromarray(
            (pcb_layout['copper_grid'] * 255).astype(np.uint8)
        ).resize((resolution, resolution))) / 255.0
    else:
        copper_scaled = pcb_layout['copper_grid']
    
    # Compute spatially-varying thermal conductivity
    # Assume 30% copper coverage in traces, 70% FR4
    k_eff = copper_scaled * copper_conductivity + (1 - copper_scaled) * fr4_conductivity
    
    # Build heat source map (W/m²) - surface heat flux approach
    # More stable than volumetric for thin components
    Q = np.zeros(n * n)
    
    for (cx, cy), power, area_cm2 in zip(
        pcb_layout['component_positions'],
        pcb_layout['power_values'],
        pcb_layout['component_areas']
    ):
        # Scale component position to resolution
        ix = int(cx * resolution / pcb_layout['grid_size'])
        iy = int(cy * resolution / pcb_layout['grid_size'])
        
        # Spread heat over component area (surface flux approach)
        # Heat flux per cell area: Power / Area
        area_cells = max(2, int(np.sqrt(area_cm2) / pcb_layout['board_size_cm'] * n))
        total_cells = (2 * area_cells + 1) ** 2
        
        # Distribute power evenly across component footprint
        heat_per_cell = power / total_cells
        
        for di in range(-area_cells, area_cells + 1):
            for dj in range(-area_cells, area_cells + 1):
                ii = np.clip(ix + di, 0, n - 1)
                jj = np.clip(iy + dj, 0, n - 1)
                idx = jj * n + ii
                # Convert to volumetric source (W/m³) using PCB thickness
                pcb_thickness_m = 0.0016  # 1.6mm standard PCB
                Q[idx] += heat_per_cell / (dx * dx * pcb_thickness_m)
    
    # Build finite difference matrix for ∇²T
    # Using 5-point stencil: (T_left + T_right + T_up + T_down - 4*T_center) / dx²
    A = lil_matrix((n*n, n*n))
    b = np.zeros(n * n)
    
    for j in range(n):
        for i in range(n):
            idx = j * n + i
            
            # Boundary conditions: Dirichlet (fixed temperature at edges)
            if i == 0 or i == n-1 or j == 0 or j == n-1:
                A[idx, idx] = 1.0
                b[idx] = ambient_temp
            else:
                # Interior points: ∇²T = -Q/k with convection
                # Get local conductivity
                k_local = k_eff[j, i]
                
                # Standard 5-point stencil with convection loss
                # ∇²T - h*A/(k*V) * (T - T_amb) = -Q/k
                # where h = convection coefficient, A = surface area, V = volume
                pcb_thickness_m = 0.0016  # 1.6mm
                convection_term = convection_coeff * dx / (k_local * pcb_thickness_m)
                
                A[idx, idx] = -4.0 - convection_term
                A[idx, idx - 1] = 1.0  # left
                A[idx, idx + 1] = 1.0  # right
                A[idx, idx - n] = 1.0  # down
                A[idx, idx + n] = 1.0  # up
                
                # Right-hand side: -Q*dx²/k - convection*T_amb
                b[idx] = -Q[idx] * dx * dx / k_local - convection_term * ambient_temp
    
    # Solve sparse linear system
    A = A.tocsr()
    T = spsolve(A, b)
    
    # Reshape to 2D grid
    temperature_grid = T.reshape((n, n))
    
    return temperature_grid


def simulate_heat_pcb(pcb_layout: Dict, 
                     mode: str = 'fem',
                     resolution: int = 100) -> np.ndarray:
    """
    Main thermal simulation interface
    
    Parameters:
    - pcb_layout: PCB structure from data_generator.py
    - mode: 'analytical' (fast, ~10ms) or 'fem' (accurate, ~1s)
    - resolution: Grid resolution
    
    Returns:
    - temperature_grid: 2D temperature field (°C)
    """
    if mode == 'analytical':
        return simulate_heat_analytical(pcb_layout, resolution)
    elif mode == 'fem':
        return simulate_heat_fem(pcb_layout, resolution)
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'analytical' or 'fem'")


def visualize_thermal_result(pcb_layout: Dict, temperature_grid: np.ndarray, 
                             save_path: str = None):
    """
    Visualize thermal simulation results
    """
    import matplotlib.pyplot as plt
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Temperature heatmap
    im1 = ax1.imshow(temperature_grid, cmap='hot', origin='lower', 
                     extent=[0, pcb_layout['board_size_cm'], 
                            0, pcb_layout['board_size_cm']])
    ax1.set_title('Temperature Distribution', fontsize=14, fontweight='bold')
    ax1.set_xlabel('X (cm)')
    ax1.set_ylabel('Y (cm)')
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label('Temperature (°C)', fontsize=12)
    
    # Mark components
    for i, ((cx, cy), power) in enumerate(zip(
        pcb_layout['component_positions'],
        pcb_layout['power_values']
    )):
        # Convert grid coords to cm
        cx_cm = cx * pcb_layout['board_size_cm'] / pcb_layout['grid_size']
        cy_cm = cy * pcb_layout['board_size_cm'] / pcb_layout['grid_size']
        ax1.plot(cx_cm, cy_cm, 'b*', markersize=15)
        ax1.text(cx_cm, cy_cm + 0.3, f'C{i+1}\n{power:.1f}W', 
                ha='center', va='bottom', color='cyan', fontsize=10, 
                fontweight='bold')
    
    # PCB layout with copper
    ax2.imshow(pcb_layout['copper_grid'], cmap='copper', origin='lower',
               extent=[0, pcb_layout['board_size_cm'], 
                      0, pcb_layout['board_size_cm']], alpha=0.6)
    ax2.set_title('PCB Copper Layer', fontsize=14, fontweight='bold')
    ax2.set_xlabel('X (cm)')
    ax2.set_ylabel('Y (cm)')
    
    # Mark components
    for i, ((cx, cy), power, area) in enumerate(zip(
        pcb_layout['component_positions'],
        pcb_layout['power_values'],
        pcb_layout['component_areas']
    )):
        cx_cm = cx * pcb_layout['board_size_cm'] / pcb_layout['grid_size']
        cy_cm = cy * pcb_layout['board_size_cm'] / pcb_layout['grid_size']
        
        # Draw component footprint
        radius = np.sqrt(area / np.pi)
        circle = plt.Circle((cx_cm, cy_cm), radius, color='red', alpha=0.7)
        ax2.add_patch(circle)
        ax2.text(cx_cm, cy_cm, f'{power:.1f}W', 
                ha='center', va='center', color='white', 
                fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved thermal visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()


if __name__ == "__main__":
    # Need PIL for image resizing
    try:
        from PIL import Image
    except ImportError:
        print("Installing Pillow for image operations...")
        import subprocess
        subprocess.check_call(['pip', 'install', 'pillow'])
        from PIL import Image
    
    from data_generator import generate_synthetic_pcb
    import time
    
    print("Testing thermal simulator...")
    
    # Generate test PCB
    pcb = generate_synthetic_pcb(n_components=3, seed=42)
    print(f"\nGenerated PCB with {len(pcb['component_positions'])} components")
    print(f"Total power: {sum(pcb['power_values']):.2f}W")
    
    # Test analytical simulation
    print("\n--- Analytical Simulation ---")
    start = time.time()
    temp_analytical = simulate_heat_pcb(pcb, mode='analytical', resolution=50)
    time_analytical = time.time() - start
    print(f"Time: {time_analytical*1000:.1f}ms")
    print(f"Temperature range: {temp_analytical.min():.2f}°C - {temp_analytical.max():.2f}°C")
    print(f"Mean: {temp_analytical.mean():.2f}°C")
    
    # Test FEM simulation
    print("\n--- FEM Simulation ---")
    start = time.time()
    temp_fem = simulate_heat_fem(pcb, resolution=50)
    time_fem = time.time() - start
    print(f"Time: {time_fem*1000:.1f}ms")
    print(f"Temperature range: {temp_fem.min():.2f}°C - {temp_fem.max():.2f}°C")
    print(f"Mean: {temp_fem.mean():.2f}°C")
    
    # Compare
    diff = np.abs(temp_fem - temp_analytical)
    print(f"\nDifference (FEM vs Analytical):")
    print(f"  Mean: {diff.mean():.2f}°C")
    print(f"  Max: {diff.max():.2f}°C")
    print(f"  FEM is {time_fem/time_analytical:.1f}x slower but more accurate")
    
    # Visualize FEM result
    visualize_thermal_result(pcb, temp_fem, save_path='fem_simulation_test.png')
