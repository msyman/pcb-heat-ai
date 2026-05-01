"""
Test UNet thermal prediction on real pic_programmer PCB
Phase 1: Parse -> Predict -> Visualize
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from models.tiny_unet import TinyUNet  # Use TinyUNet instead
from kicad_parser import _parse_kicad_pcb_copper
from pathlib import Path

def test_pic_programmer_thermal():
    """
    Complete Phase 1 pipeline:
    1. Parse pic_programmer.kicad_pcb (DONE ✓)
    2. Load UNet model
    3. Run thermal prediction
    4. Visualize results
    """
    print("=" * 70)
    print("🔥 Phase 1: Thermal Analysis on pic_programmer PCB")
    print("=" * 70)
    
    # Paths
    pcb_path = Path('test_real_pcb/pic_programmer/pic_programmer.kicad_pcb')
    power_csv = Path('test_real_pcb/pic_programmer/power.csv')
    model_path = Path('models/unet_thermal.pth')
    
    # Check if model exists
    if not model_path.exists():
        print(f"\n❌ Model not found: {model_path}")
        print("   Please train the model first:")
        print("   python train_unet.py")
        return
    
    print(f"\n📂 Files:")
    print(f"  PCB: {pcb_path}")
    print(f"  Power CSV: {power_csv}")
    print(f"  Model: {model_path}")
    
    # Step 1: Parse PCB (using fixed parser)
    print(f"\n🔧 Step 1: Parsing PCB...")
    try:
        copper_map, power_map, info = _parse_kicad_pcb_copper(
            str(pcb_path), 
            str(power_csv),
            resolution=256
        )
        print(f"  ✓ Copper coverage: {info['copper_coverage']:.1%}")
        print(f"  ✓ Total power: {info['total_power']:.2f}W")
        print(f"  ✓ Board size: {info['board_size_mm']}")
        print(f"  ✓ Components: {info['num_components']}")
    except Exception as e:
        print(f"  ❌ Parse failed: {e}")
        return
    
    # Step 2: Load UNet model
    print(f"\n🧠 Step 2: Loading UNet model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")
    
    try:
        model = TinyUNet()  # Use TinyUNet
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        print(f"  ✓ Model loaded successfully")
    except Exception as e:
        print(f"  ❌ Model load failed: {e}")
        return
    
    # Step 3: Prepare input and run inference
    print(f"\n🔮 Step 3: Running thermal prediction...")
    try:
        # Convert numpy arrays to torch tensors
        copper_tensor = torch.tensor(copper_map, dtype=torch.float32)
        power_tensor = torch.tensor(power_map, dtype=torch.float32)
        
        # Stack as 2-channel input [1, 2, 256, 256]
        input_tensor = torch.stack([copper_tensor, power_tensor]).unsqueeze(0)
        input_tensor = input_tensor.to(device)
        
        print(f"  Input shape: {input_tensor.shape}")
        print(f"  Copper range: {copper_tensor.min():.3f} - {copper_tensor.max():.3f}")
        print(f"  Power range: {power_tensor.min():.3f} - {power_tensor.max():.3f}")
        
        # Run inference
        with torch.no_grad():
            temp_prediction = model(input_tensor)
        
        # Convert back to numpy
        temp_map = temp_prediction[0, 0].cpu().numpy()
        
        print(f"  ✓ Prediction complete")
        print(f"  Temperature range: {temp_map.min():.1f}°C - {temp_map.max():.1f}°C")
        print(f"  Mean temp: {temp_map.mean():.1f}°C")
        
    except Exception as e:
        print(f"  ❌ Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 4: Visualize results
    print(f"\n📊 Step 4: Visualizing results...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Copper map
    ax = axes[0, 0]
    im = ax.imshow(copper_map, cmap='gray', origin='lower')
    ax.set_title(f'Copper Layer ({info["copper_coverage"]:.1%} coverage)', fontsize=12, fontweight='bold')
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')
    plt.colorbar(im, ax=ax, label='Copper density')
    
    # Power map
    ax = axes[0, 1]
    im = ax.imshow(power_map, cmap='YlOrRd', origin='lower')
    ax.set_title(f'Power Distribution ({info["total_power"]:.2f}W total)', fontsize=12, fontweight='bold')
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')
    plt.colorbar(im, ax=ax, label='Power density (W/px²)')
    
    # Temperature prediction (heatmap)
    ax = axes[1, 0]
    im = ax.imshow(temp_map, cmap='hot', origin='lower')
    ax.set_title(f'Temperature Prediction (AI)', fontsize=12, fontweight='bold')
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')
    cbar = plt.colorbar(im, ax=ax, label='Temperature (°C)')
    
    # Mark hotspots
    hotspot_threshold = temp_map.mean() + 2 * temp_map.std()
    hotspots = np.where(temp_map > hotspot_threshold)
    if len(hotspots[0]) > 0:
        ax.scatter(hotspots[1], hotspots[0], c='cyan', s=20, marker='x', label='Hotspots')
        ax.legend()
    
    # Temperature histogram
    ax = axes[1, 1]
    ax.hist(temp_map.flatten(), bins=50, color='orangered', alpha=0.7, edgecolor='black')
    ax.axvline(temp_map.mean(), color='blue', linestyle='--', linewidth=2, label=f'Mean: {temp_map.mean():.1f}°C')
    ax.axvline(temp_map.max(), color='red', linestyle='--', linewidth=2, label=f'Max: {temp_map.max():.1f}°C')
    ax.set_title('Temperature Distribution', fontsize=12, fontweight='bold')
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('Pixel count')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save visualization
    output_path = 'pic_programmer_thermal_analysis.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {output_path}")
    
    # Show plot
    plt.show()
    
    # Summary
    print("\n" + "=" * 70)
    print("📋 THERMAL ANALYSIS SUMMARY")
    print("=" * 70)
    print(f"Board: pic_programmer ({info['board_size_mm'][0]:.1f}×{info['board_size_mm'][1]:.1f}mm)")
    print(f"Components: {info['num_components']}")
    print(f"Total Power: {info['total_power']:.2f}W")
    print(f"Copper Coverage: {info['copper_coverage']:.1%}")
    print(f"\nThermal Results:")
    print(f"  Average Temperature: {temp_map.mean():.1f}°C")
    print(f"  Maximum Temperature: {temp_map.max():.1f}°C")
    print(f"  Minimum Temperature: {temp_map.min():.1f}°C")
    print(f"  Temperature Range: {temp_map.max() - temp_map.min():.1f}°C")
    
    # Thermal warnings
    print(f"\n⚠️  Thermal Assessment:")
    if temp_map.max() > 85:
        print(f"  🔴 CRITICAL: Peak temp {temp_map.max():.1f}°C exceeds safe limit (85°C)")
    elif temp_map.max() > 70:
        print(f"  🟡 WARNING: Peak temp {temp_map.max():.1f}°C approaching limit")
    else:
        print(f"  🟢 OK: Peak temp {temp_map.max():.1f}°C within safe range")
    
    hotspot_count = np.sum(temp_map > hotspot_threshold)
    print(f"  Hotspot pixels: {hotspot_count} ({hotspot_count/(256*256)*100:.2f}% of board)")
    
    print("=" * 70)
    print("✓ Phase 1 Complete!")
    print("=" * 70)


if __name__ == "__main__":
    test_pic_programmer_thermal()
