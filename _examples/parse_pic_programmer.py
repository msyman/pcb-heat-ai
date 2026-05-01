"""
Parse the real KiCad pic_programmer project
"""

import zipfile
from pathlib import Path
from kicad_parser import parse_kicad, KiCadParser
import matplotlib.pyplot as plt

# Find and extract the downloaded project
downloads = Path.home() / "Downloads"
zip_file = downloads / "kicad-master-demos-pic_programmer.zip"

if not zip_file.exists():
    print(f"❌ File not found: {zip_file}")
    exit(1)

print("="*70)
print("🔍 Parsing Real KiCad Project: pic_programmer")
print("="*70)

# Extract to workspace
extract_dir = Path("test_real_pcb/pic_programmer")
extract_dir.mkdir(parents=True, exist_ok=True)

print(f"\n📦 Extracting: {zip_file.name}")
with zipfile.ZipFile(zip_file, 'r') as z:
    z.extractall(extract_dir)
    print(f"✓ Extracted to: {extract_dir}")

# Find .kicad_pcb file
kicad_files = list(extract_dir.rglob("*.kicad_pcb"))

if not kicad_files:
    print("❌ No .kicad_pcb files found!")
    exit(1)

pcb_file = kicad_files[0]
print(f"\n✓ Found KiCad PCB: {pcb_file.name}")
print(f"  Path: {pcb_file}")
print(f"  Size: {pcb_file.stat().st_size / 1024:.1f} KB")

# Parse the PCB
print("\n" + "="*70)
print("🔍 Parsing PCB with KiCad Parser...")
print("="*70)

parser = KiCadParser(grid_size=256)

# Create a simple power.csv for this board
power_csv_path = extract_dir / "power.csv"
print(f"\n📝 Creating sample power.csv...")

# For demo, assign some power values to components
with open(power_csv_path, 'w') as f:
    f.write("Designator,Power\n")
    f.write("U1,2.5\n")
    f.write("U2,1.5\n")
    f.write("U3,0.5\n")
    f.write("D1,0.1\n")
    f.write("D2,0.1\n")
    
print(f"✓ Created: {power_csv_path}")

# Parse the project
try:
    pcb_data = parser.parse_kicad_project(
        project_path=str(pcb_file.parent),
        power_csv=str(power_csv_path)
    )
    
    print("\n" + "="*70)
    print("✅ PARSING COMPLETE!")
    print("="*70)
    
    print(f"\n📊 Extracted Data:")
    print(f"  Components found:   {pcb_data['metadata']['n_components']}")
    print(f"  Total power:        {pcb_data['metadata']['total_power_w']:.2f}W")
    print(f"  Copper coverage:    {pcb_data['metadata']['copper_coverage']*100:.1f}%")
    print(f"  Board size:         {pcb_data['board_outline']['width_mm']:.0f}mm × {pcb_data['board_outline']['height_mm']:.0f}mm")
    print(f"  Grid resolution:    {pcb_data['copper_map'].shape}")
    
    if pcb_data['component_list']:
        print(f"\n🔌 Components Parsed:")
        print(f"{'Ref':<10} {'Position (mm)':<25} {'Power (W)'}")
        print("-"*70)
        for comp in pcb_data['component_list'][:10]:  # Show first 10
            pos = f"({comp['x_mm']:.1f}, {comp['y_mm']:.1f})"
            pwr = comp.get('power_w', 0.0)
            print(f"{comp['reference']:<10} {pos:<25} {pwr:.2f}")
        
        if len(pcb_data['component_list']) > 10:
            print(f"  ... and {len(pcb_data['component_list']) - 10} more components")
    
    # Visualize
    print(f"\n🎨 Creating visualization...")
    parser.visualize(pcb_data, save_path='real_kicad_parsed.png')
    
    print("\n" + "="*70)
    print("✅ SUCCESS! Real KiCad project parsed successfully!")
    print("="*70)
    print(f"\n📁 Files created:")
    print(f"  - real_kicad_parsed.png (visualization)")
    print(f"  - Parsed data ready for U-Net model")
    
    # Open visualization
    import subprocess
    subprocess.run(['start', 'real_kicad_parsed.png'], shell=True)
    
except Exception as e:
    print(f"\n❌ Parsing error: {e}")
    import traceback
    traceback.print_exc()
