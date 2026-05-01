"""Re-parse the real PCB with correct component power values"""
from kicad_parser import KiCadParser

parser = KiCadParser(grid_size=256)

pcb_data = parser.parse_kicad_project(
    project_path='test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer',
    power_csv='test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer/power.csv'
)

print("\n" + "="*70)
print("✅ REAL PCB FULLY PARSED!")
print("="*70)
print(f"\n📊 Extracted Data:")
print(f"  Components found:   {pcb_data['metadata']['n_components']}")
print(f"  Total power:        {pcb_data['metadata']['total_power_w']:.2f}W")
print(f"  Copper coverage:    {pcb_data['metadata']['copper_coverage']*100:.1f}%")
print(f"  Board size:         {pcb_data['board_outline']['width_mm']:.0f}mm × {pcb_data['board_outline']['height_mm']:.0f}mm")
print(f"  Grid resolution:    {pcb_data['copper_map'].shape}")

print(f"\n🔌 Component Power Breakdown:")
print(f"{'Type':<10} {'Count':<8} {'Total Power (W)'}")
print("-"*70)

# Group by type
by_type = {}
for comp in pcb_data['component_list']:
    comp_type = comp['reference'][0]  # First letter (U, R, C, etc.)
    pwr = comp.get('power_w', 0.0)
    if comp_type not in by_type:
        by_type[comp_type] = {'count': 0, 'power': 0.0}
    by_type[comp_type]['count'] += 1
    by_type[comp_type]['power'] += pwr

for comp_type, data in sorted(by_type.items()):
    print(f"{comp_type:<10} {data['count']:<8} {data['power']:.2f}")

print("\n🎨 Creating visualization...")
parser.visualize(pcb_data, save_path='real_pcb_with_power.png')

print("\n" + "="*70)
print("✅ COMPLETE! Real KiCad PCB with components and power!")
print("="*70)
print(f"\n📁 Visualization saved: real_pcb_with_power.png")
print(f"\nThis data is ready to train the U-Net model!")

# Open the image
import subprocess
subprocess.run(['start', 'real_pcb_with_power.png'], shell=True)
