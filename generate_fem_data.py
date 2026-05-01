import numpy as np
from scipy.sparse import diags, lil_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt

def simulate_pcb_thermal_fem(components, board_size=10, resolution=100, 
                             copper_conductivity=400, fr4_conductivity=0.3,
                             ambient_temp=25, convection_coeff=10):
    """
    Real FEM-based PCB thermal simulation using finite difference method
    
    Solves steady-state 2D heat equation: ∇²T = -Q/k
    
    Parameters:
    - components: list of (x, y, power, area) tuples
    - board_size: board dimension in cm
    - resolution: grid resolution
    - copper_conductivity: W/(m·K) for copper
    - fr4_conductivity: W/(m·K) for FR4
    - ambient_temp: °C
    - convection_coeff: W/(m²·K) heat transfer to air
    
    Returns:
    - temperature_field: 2D array of temperatures
    """
    
    n = resolution
    dx = board_size / (n - 1)  # Grid spacing in cm
    dx_m = dx / 100  # Convert to meters
    
    # Material properties (effective 2-layer PCB)
    copper_fraction = 0.3  # 30% copper coverage
    k_eff = (copper_fraction * copper_conductivity + 
             (1 - copper_fraction) * fr4_conductivity)
    
    # Create heat source map (W/m³)
    Q = np.zeros(n * n)
    
    for x_cm, y_cm, power, area_cm2 in components:
        # Convert to grid indices
        ix = int(x_cm / board_size * (n - 1))
        iy = int(y_cm / board_size * (n - 1))
        
        # Component dimensions
        area_m2 = area_cm2 / 10000  # cm² to m²
        thickness_m = 0.001  # 1mm component thickness
        volume_m3 = area_m2 * thickness_m
        
        # Spread heat over area
        area_cells = int(np.sqrt(area_cm2) / board_size * n)
        area_cells = max(1, area_cells)
        
        # Heat generation rate per unit volume (W/m³)
        q_vol = power / volume_m3
        
        for di in range(-area_cells//2, area_cells//2 + 1):
            for dj in range(-area_cells//2, area_cells//2 + 1):
                ii = np.clip(ix + di, 0, n - 1)
                jj = np.clip(iy + dj, 0, n - 1)
                idx = jj * n + ii
                Q[idx] += q_vol / (area_cells * area_cells)
    
    # Build finite difference matrix for ∇²T
    # 5-point stencil: T[i-1,j] + T[i+1,j] + T[i,j-1] + T[i,j+1] - 4*T[i,j]
    A = lil_matrix((n*n, n*n))
    b = np.zeros(n * n)
    
    for j in range(n):
        for i in range(n):
            idx = j * n + i
            
            # Boundary conditions (Dirichlet: fixed ambient temp)
            if i == 0 or i == n-1 or j == 0 or j == n-1:
                A[idx, idx] = 1.0
                b[idx] = ambient_temp
            else:
                # Interior points: ∇²T = -Q/k
                A[idx, idx] = -4.0
                A[idx, idx - 1] = 1.0  # left
                A[idx, idx + 1] = 1.0  # right
                A[idx, idx - n] = 1.0  # down
                A[idx, idx + n] = 1.0  # up
                
                b[idx] = -Q[idx] * dx_m * dx_m / k_eff
    
    # Solve linear system
    A = A.tocsr()
    T = spsolve(A, b)
    
    # Reshape to 2D
    return T.reshape((n, n))


# Example usage and comparison
if __name__ == "__main__":
    print("Generating FEM-based thermal simulation...")
    
    # Define components: (x_cm, y_cm, power_W, area_cm²)
    components = [
        (3, 3, 2.0, 1.0),  # Component 1: 2W, 1cm²
        (7, 7, 1.5, 0.5),  # Component 2: 1.5W, 0.5cm²
        (5, 2, 1.0, 0.3),  # Component 3: 1W, 0.3cm²
    ]
    
    # Run FEM simulation with lower resolution for speed
    print("Running FEM simulation (this may take a moment)...")
    temps_fem = simulate_pcb_thermal_fem(components, resolution=30)
    print("FEM simulation complete!")
    
    # Compare with analytical (old method)
    from train import analytical_temp, multi_component_temp
    
    x = np.linspace(0, 10, 30)
    y = np.linspace(0, 10, 30)
    X, Y = np.meshgrid(x, y)
    
    print("Generating analytical comparison...")
    temps_analytical = np.zeros((30, 30))
    for i in range(30):
        for j in range(30):
            data_row = [X[i,j], Y[i,j]]
            for cx, cy, power, area in components:
                data_row.extend([power, cx/10, cy/10])
            temps_analytical[i, j] = multi_component_temp(X[i,j], Y[i,j], data_row)
    
    # Visualize comparison
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    
    # FEM result
    im1 = ax1.contourf(X, Y, temps_fem, levels=20, cmap='hot')
    ax1.set_title("FEM Simulation (Real Physics)")
    plt.colorbar(im1, ax=ax1, label='Temp (°C)')
    ax1.set_xlabel("X (cm)")
    ax1.set_ylabel("Y (cm)")
    
    # Analytical result
    im2 = ax2.contourf(X, Y, temps_analytical, levels=20, cmap='hot')
    ax2.set_title("Analytical (Current Model)")
    plt.colorbar(im2, ax=ax2, label='Temp (°C)')
    ax2.set_xlabel("X (cm)")
    ax2.set_ylabel("Y (cm)")
    
    # Difference
    diff = temps_fem - temps_analytical
    im3 = ax3.contourf(X, Y, diff, levels=20, cmap='coolwarm')
    ax3.set_title("Difference (FEM - Analytical)")
    plt.colorbar(im3, ax=ax3, label='Temp Diff (°C)')
    ax3.set_xlabel("X (cm)")
    ax3.set_ylabel("Y (cm)")
    
    plt.tight_layout()
    plt.savefig('fem_vs_analytical.png', dpi=150)
    print(f"Saved comparison to 'fem_vs_analytical.png'")
    print(f"Max FEM temp: {temps_fem.max():.2f}°C")
    print(f"Max analytical temp: {temps_analytical.max():.2f}°C")
    print(f"Mean difference: {np.mean(np.abs(diff)):.2f}°C")
