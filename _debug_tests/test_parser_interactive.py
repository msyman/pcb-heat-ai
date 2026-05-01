"""
Interactive KiCad Parser Demo
Test the parser and visualize results
"""

from kicad_parser import parse_kicad, KiCadParser
from data_generator import generate_synthetic_pcb
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def create_test_pcb_data():
    """Create a test PCB to simulate parsing"""
    print("🔧 Generating synthetic test PCB...")
    pcb = generate_synthetic_pcb(
        n_components=5,
        grid_size=256,
        seed=42,
        add_ground_plane=True
    )
    
    print(f"✓ Generated PCB with:")
    print(f"  - Components: {len(pcb['component_positions'])}")
    print(f"  - Total power: {sum(pcb['power_values']):.2f}W")
    print(f"  - Board size: {pcb['board_size_cm']}cm × {pcb['board_size_cm']}cm")
    
    return pcb

def simulate_kicad_parsing(pcb):
    """Simulate what the KiCad parser would extract"""
    print("\n📋 Simulating KiCad parser output...")
    
    parser = KiCadParser(grid_size=256)
    
    # Simulate parsing by converting synthetic data to parser format
    parsed_data = {
        'copper_map': pcb['copper_grid'],
        'power_map': np.zeros((256, 256)),
        'component_list': [],
        'board_outline': {'width_mm': 100, 'height_mm': 100},
        'metadata': {
            'grid_size': 256,
            'n_components': len(pcb['component_positions']),
            'total_power_w': sum(pcb['power_values']),
            'copper_coverage': pcb['copper_grid'].mean(),
            'source': 'synthetic_test'
        }
    }
    
    # Add components with realistic data
    for idx, ((x, y), power, area) in enumerate(zip(
        pcb['component_positions'],
        pcb['power_values'],
        pcb['component_areas']
    )):
        comp = {
            'reference': f"U{idx+1}",
            'x_mm': x / pcb['grid_size'] * 100,
            'y_mm': y / pcb['grid_size'] * 100,
            'power_w': power,
            'area_cm2': area
        }
        parsed_data['component_list'].append(comp)
    
    # Create power map
    parsed_data['power_map'] = parser._create_power_map(
        parsed_data['component_list'],
        parsed_data['board_outline']
    )
    
    return parsed_data

def print_parsed_data(data):
    """Print parsed data in readable format"""
    print("\n" + "="*70)
    print("📊 PARSED DATA SUMMARY")
    print("="*70)
    
    print("\n🔌 Components Found:")
    print(f"{'Ref':<8} {'Position (mm)':<20} {'Power (W)':<12} {'Area (cm²)':<12}")
    print("-"*70)
    for comp in data['component_list']:
        pos = f"({comp['x_mm']:.1f}, {comp['y_mm']:.1f})"
        print(f"{comp['reference']:<8} {pos:<20} {comp['power_w']:<12.2f} {comp.get('area_cm2', 0):<12.2f}")
    
    print(f"\n📏 Board Outline:")
    print(f"  Width:  {data['board_outline']['width_mm']:.1f} mm")
    print(f"  Height: {data['board_outline']['height_mm']:.1f} mm")
    
    print(f"\n🔥 Thermal Summary:")
    print(f"  Total Power:      {data['metadata']['total_power_w']:.2f} W")
    print(f"  Copper Coverage:  {data['metadata']['copper_coverage']*100:.1f}%")
    print(f"  Grid Resolution:  {data['metadata']['grid_size']}×{data['metadata']['grid_size']}")
    
    print(f"\n📈 Array Statistics:")
    print(f"  Copper Map:  shape={data['copper_map'].shape}, "
          f"range=[{data['copper_map'].min():.2f}, {data['copper_map'].max():.2f}]")
    print(f"  Power Map:   shape={data['power_map'].shape}, "
          f"range=[{data['power_map'].min():.2e}, {data['power_map'].max():.2e}] W/m²")
    print(f"               max density at pixel: {np.unravel_index(data['power_map'].argmax(), data['power_map'].shape)}")
    
    print("="*70)

def visualize_detailed(data, save_path='kicad_parsed_detailed.png'):
    """Create detailed visualization of parsed data"""
    print(f"\n🎨 Creating detailed visualization...")
    
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Copper Layer
    ax1 = plt.subplot(2, 3, 1)
    im1 = ax1.imshow(data['copper_map'], cmap='copper', origin='lower')
    ax1.set_title(f"1. Copper Layer\nCoverage: {data['metadata']['copper_coverage']*100:.1f}%", 
                  fontsize=14, fontweight='bold')
    ax1.set_xlabel('X (pixels)')
    ax1.set_ylabel('Y (pixels)')
    plt.colorbar(im1, ax=ax1, label='Copper (1) / FR4 (0)')
    
    # Mark component positions
    for comp in data['component_list']:
        x = comp['x_mm'] / 100 * 256
        y = comp['y_mm'] / 100 * 256
        ax1.plot(x, y, 'r*', markersize=15, markeredgecolor='yellow', markeredgewidth=2)
    
    # 2. Power Density Map
    ax2 = plt.subplot(2, 3, 2)
    im2 = ax2.imshow(data['power_map'], cmap='hot', origin='lower')
    ax2.set_title(f"2. Power Density Map\nTotal: {data['metadata']['total_power_w']:.1f}W", 
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel('X (pixels)')
    ax2.set_ylabel('Y (pixels)')
    plt.colorbar(im2, ax=ax2, label='W/m²', format='%.1e')
    
    # 3. Combined Overlay
    ax3 = plt.subplot(2, 3, 3)
    # Show copper as grayscale base
    ax3.imshow(data['copper_map'], cmap='gray', alpha=0.4, origin='lower')
    # Overlay power as hot colors
    im3 = ax3.imshow(data['power_map'], cmap='hot', alpha=0.6, origin='lower')
    ax3.set_title(f"3. Combined View\n{len(data['component_list'])} Components", 
                  fontsize=14, fontweight='bold')
    ax3.set_xlabel('X (pixels)')
    ax3.set_ylabel('Y (pixels)')
    plt.colorbar(im3, ax=ax3, label='Power Density (W/m²)', format='%.1e')
    
    # Mark and label components
    for comp in data['component_list']:
        x = comp['x_mm'] / 100 * 256
        y = comp['y_mm'] / 100 * 256
        ax3.plot(x, y, 'r*', markersize=20, markeredgecolor='yellow', markeredgewidth=2)
        ax3.text(x, y+10, f"{comp['reference']}\n{comp['power_w']:.1f}W", 
                ha='center', va='bottom', color='yellow', fontsize=9, 
                fontweight='bold', bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
    
    # 4. Copper Histogram
    ax4 = plt.subplot(2, 3, 4)
    copper_pixels = data['copper_map'].flatten()
    ax4.hist([copper_pixels[copper_pixels == 0], copper_pixels[copper_pixels > 0]], 
             bins=20, label=['FR4', 'Copper'], stacked=True, color=['brown', 'orange'])
    ax4.set_title('4. Copper Distribution', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Pixel Value')
    ax4.set_ylabel('Count')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Power Distribution (cross-section)
    ax5 = plt.subplot(2, 3, 5)
    # Take vertical slice through middle
    mid_x = 128
    power_slice = data['power_map'][:, mid_x]
    ax5.plot(power_slice, linewidth=2, color='red')
    ax5.set_title(f'5. Power Cross-Section (X={mid_x})', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Y (pixels)')
    ax5.set_ylabel('Power Density (W/m²)')
    ax5.grid(True, alpha=0.3)
    ax5.fill_between(range(len(power_slice)), power_slice, alpha=0.3, color='red')
    
    # Mark component positions on slice
    for comp in data['component_list']:
        y = comp['y_mm'] / 100 * 256
        if abs(comp['x_mm'] / 100 * 256 - mid_x) < 20:  # Near this slice
            ax5.axvline(y, color='yellow', linestyle='--', alpha=0.7)
            ax5.text(y, ax5.get_ylim()[1]*0.9, comp['reference'], 
                    rotation=90, va='top', fontsize=8)
    
    # 6. Component Power Chart
    ax6 = plt.subplot(2, 3, 6)
    refs = [c['reference'] for c in data['component_list']]
    powers = [c['power_w'] for c in data['component_list']]
    colors = plt.cm.hot(np.linspace(0.3, 0.9, len(refs)))
    
    bars = ax6.barh(refs, powers, color=colors, edgecolor='black', linewidth=2)
    ax6.set_title('6. Component Power Distribution', fontsize=14, fontweight='bold')
    ax6.set_xlabel('Power (W)')
    ax6.set_ylabel('Component')
    ax6.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, (bar, power) in enumerate(zip(bars, powers)):
        ax6.text(power + 0.1, i, f'{power:.2f}W', va='center', fontsize=10, fontweight='bold')
    
    plt.suptitle('KiCad Parser Output - Detailed Analysis', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved detailed visualization to: {save_path}")
    
    return fig

def main():
    print("="*70)
    print("🔍 KiCad Parser Interactive Demo")
    print("="*70)
    
    # Step 1: Create test PCB
    pcb = create_test_pcb_data()
    
    # Step 2: Simulate parsing
    parsed_data = simulate_kicad_parsing(pcb)
    
    # Step 3: Print parsed data
    print_parsed_data(parsed_data)
    
    # Step 4: Create visualizations
    visualize_detailed(parsed_data)
    
    # Open visualization
    print(f"\n📂 Opening visualization...")
    import subprocess
    subprocess.run(['start', 'kicad_parsed_detailed.png'], shell=True)
    
    print("\n" + "="*70)
    print("✅ Demo Complete!")
    print("="*70)
    print("\n💡 What the parser extracted:")
    print("  1. Copper layer pattern (orange/brown map)")
    print("  2. Component positions (red stars)")
    print("  3. Power density distribution (heat map)")
    print("  4. Component-level data (reference, position, power)")
    print("\n🎯 This data is ready to feed into the U-Net model for thermal prediction!")
    print("="*70)

if __name__ == "__main__":
    main()
