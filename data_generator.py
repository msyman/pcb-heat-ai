"""
Module 1: Synthetic PCB Data Generator
Generates random PCB layouts with copper traces and components
"""

import numpy as np
from typing import Dict, List, Tuple

def draw_line(grid: np.ndarray, x0: int, y0: int, x1: int, y1: int, thickness: int = 3) -> np.ndarray:
    """
    Draw a line on grid using Bresenham algorithm with thickness
    """
    # Bresenham's line algorithm
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    
    points = []
    x, y = x0, y0
    
    while True:
        points.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    
    # Add thickness by drawing circles around each point
    for px, py in points:
        for dx in range(-thickness//2, thickness//2 + 1):
            for dy in range(-thickness//2, thickness//2 + 1):
                if dx*dx + dy*dy <= (thickness//2)**2:
                    nx, ny = px + dx, py + dy
                    if 0 <= nx < grid.shape[0] and 0 <= ny < grid.shape[1]:
                        grid[ny, nx] = 1
    
    return grid


def draw_copper_polygon(grid: np.ndarray, x_center: int, y_center: int, 
                       width: int, height: int) -> np.ndarray:
    """Draw a rectangular copper pour (thermal pad)"""
    x_start = max(0, x_center - width//2)
    x_end = min(grid.shape[1], x_center + width//2)
    y_start = max(0, y_center - height//2)
    y_end = min(grid.shape[0], y_center + height//2)
    
    grid[y_start:y_end, x_start:x_end] = 1
    return grid


def generate_synthetic_pcb(n_components: int = 3, 
                          grid_size: int = 100,
                          n_traces: int = 5,
                          add_ground_plane: bool = True,
                          seed: int = None) -> Dict:
    """
    Creates a random PCB layout as structured data.
    
    Parameters:
    - n_components: Number of heat-generating components
    - grid_size: Resolution of the grid (100 = 100x100 pixels)
    - n_traces: Number of random copper traces
    - add_ground_plane: Add partial ground plane (30-50% coverage)
    - seed: Random seed for reproducibility
    
    Returns:
    Dictionary with:
        'copper_grid': grid_size x grid_size binary map (1=copper, 0=FR4)
        'component_positions': List of (x, y) tuples in grid coordinates
        'power_values': List of power values in Watts
        'component_areas': List of component areas in grid cells²
        'board_size_cm': Physical board size in cm (default 10x10)
    """
    if seed is not None:
        np.random.seed(seed)
    
    # 1. Initialize empty board (FR4)
    copper = np.zeros((grid_size, grid_size))
    
    # 2. Add ground plane (partial coverage, typical for real PCBs)
    if add_ground_plane:
        coverage = np.random.uniform(0.3, 0.5)  # 30-50% copper coverage
        for _ in range(int(grid_size * grid_size * coverage / 100)):
            # Random patches of ground plane
            x = np.random.randint(0, grid_size)
            y = np.random.randint(0, grid_size)
            w = np.random.randint(5, 20)
            h = np.random.randint(5, 20)
            copper = draw_copper_polygon(copper, x, y, w, h)
    
    # 3. Add copper traces (signal routing)
    for _ in range(n_traces):
        x0 = np.random.randint(0, grid_size)
        y0 = np.random.randint(0, grid_size)
        x1 = np.random.randint(0, grid_size)
        y1 = np.random.randint(0, grid_size)
        thickness = np.random.randint(2, 6)  # Typical trace width
        copper = draw_line(copper, x0, y0, x1, y1, thickness)
    
    # 4. Place components (avoid overlap, ensure spacing)
    positions = []
    power_values = []
    areas = []
    min_spacing = 15  # Minimum distance between components
    
    attempts = 0
    while len(positions) < n_components and attempts < 1000:
        attempts += 1
        
        # Random position with edge margin
        cx = np.random.randint(15, grid_size - 15)
        cy = np.random.randint(15, grid_size - 15)
        
        # Check distance from existing components
        if all(np.sqrt((cx-px)**2 + (cy-py)**2) > min_spacing 
               for px, py in positions):
            
            positions.append((cx, cy))
            
            # Power: realistic range for PCB components
            # Small: 0.5-2W (resistors, LEDs)
            # Medium: 2-5W (regulators, drivers)
            # Large: 5-10W (MCUs, power transistors)
            power = np.random.choice([
                np.random.uniform(0.5, 2.0),   # 50% small
                np.random.uniform(2.0, 5.0),   # 30% medium
                np.random.uniform(5.0, 10.0)   # 20% large
            ], p=[0.5, 0.3, 0.2])
            power_values.append(power)
            
            # Component area (correlates with power)
            # Small: 0.1-0.5 cm²
            # Medium: 0.5-2.0 cm²
            # Large: 2.0-5.0 cm²
            if power < 2.0:
                area = np.random.uniform(0.1, 0.5)
            elif power < 5.0:
                area = np.random.uniform(0.5, 2.0)
            else:
                area = np.random.uniform(2.0, 5.0)
            areas.append(area)
            
            # Add thermal pad under component
            pad_size = int(np.sqrt(area) * grid_size / 10)  # Convert cm² to grid cells
            copper = draw_copper_polygon(copper, cx, cy, pad_size, pad_size)
    
    if len(positions) < n_components:
        print(f"Warning: Could only place {len(positions)}/{n_components} components")
    
    return {
        'copper_grid': copper,
        'component_positions': positions,
        'power_values': power_values,
        'component_areas': areas,
        'board_size_cm': 10.0,  # Standard 10x10 cm board
        'grid_size': grid_size
    }


def visualize_pcb_layout(pcb_layout: Dict, save_path: str = None):
    """
    Visualize the generated PCB layout
    """
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Show copper layer
    ax.imshow(pcb_layout['copper_grid'], cmap='copper', alpha=0.5)
    
    # Mark components
    for i, ((x, y), power, area) in enumerate(zip(
        pcb_layout['component_positions'],
        pcb_layout['power_values'],
        pcb_layout['component_areas']
    )):
        # Draw component as circle (size proportional to area)
        radius = np.sqrt(area) * pcb_layout['grid_size'] / (2 * np.sqrt(np.pi) * 10)
        circle = plt.Circle((x, y), radius, color='red', alpha=0.7)
        ax.add_patch(circle)
        
        # Label
        ax.text(x, y, f'{power:.1f}W', 
                ha='center', va='center', color='white', 
                fontsize=10, fontweight='bold')
    
    ax.set_xlim(0, pcb_layout['grid_size'])
    ax.set_ylim(0, pcb_layout['grid_size'])
    ax.set_aspect('equal')
    ax.set_title(f"Synthetic PCB Layout ({len(pcb_layout['component_positions'])} components)")
    ax.set_xlabel("X (grid units)")
    ax.set_ylabel("Y (grid units)")
    
    # Add legend
    copper_patch = plt.Rectangle((0, 0), 1, 1, fc='orange', alpha=0.5, label='Copper')
    component_patch = plt.Circle((0, 0), 1, fc='red', alpha=0.7, label='Components')
    ax.legend(handles=[copper_patch, component_patch], loc='upper right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved PCB layout to {save_path}")
    else:
        plt.show()
    
    plt.close()


def generate_batch_pcbs(n_samples: int, n_components: int = 3, 
                       vary_components: bool = True) -> List[Dict]:
    """
    Generate a batch of synthetic PCB layouts for training
    
    Parameters:
    - n_samples: Number of PCB layouts to generate
    - n_components: Base number of components (or max if vary_components=True)
    - vary_components: If True, randomly vary number of components (1 to n_components)
    
    Returns:
    List of PCB layout dictionaries
    """
    pcbs = []
    for i in range(n_samples):
        n_comp = np.random.randint(1, n_components + 1) if vary_components else n_components
        pcb = generate_synthetic_pcb(
            n_components=n_comp,
            seed=i,  # Reproducibility
            add_ground_plane=np.random.choice([True, False], p=[0.7, 0.3])
        )
        pcbs.append(pcb)
        
        if (i + 1) % 100 == 0:
            print(f"Generated {i + 1}/{n_samples} PCB layouts...")
    
    return pcbs


if __name__ == "__main__":
    print("Testing synthetic PCB generator...")
    
    # Generate single PCB
    pcb = generate_synthetic_pcb(n_components=3)
    print(f"\nGenerated PCB with:")
    print(f"  - {len(pcb['component_positions'])} components")
    print(f"  - Power values: {[f'{p:.2f}W' for p in pcb['power_values']]}")
    print(f"  - Component areas: {[f'{a:.2f}cm²' for a in pcb['component_areas']]}")
    print(f"  - Copper coverage: {pcb['copper_grid'].mean()*100:.1f}%")
    print(f"  - Board size: {pcb['board_size_cm']}cm × {pcb['board_size_cm']}cm")
    
    # Visualize
    visualize_pcb_layout(pcb, save_path='synthetic_pcb_example.png')
    
    # Test batch generation
    print("\nGenerating batch of 10 PCBs...")
    batch = generate_batch_pcbs(n_samples=10, n_components=3, vary_components=True)
    print(f"Successfully generated {len(batch)} PCB layouts")
    
    # Statistics
    powers = [sum(pcb['power_values']) for pcb in batch]
    print(f"\nTotal power per PCB: {np.mean(powers):.2f}W ± {np.std(powers):.2f}W")
    print(f"Range: {min(powers):.2f}W - {max(powers):.2f}W")
