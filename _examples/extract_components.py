"""Extract component references from the real PCB"""
import re
from pathlib import Path

pcb_file = Path("test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer/pic_programmer.kicad_pcb")

content = pcb_file.read_text(encoding='utf-8')

# Find all component references
refs = set(re.findall(r'\(property\s+"Reference"\s+"([A-Z]+\d+)"', content))

print("="*50)
print(f"Found {len(refs)} components in pic_programmer:")
print("="*50)

for ref in sorted(refs):
    print(ref)

print("\n" + "="*50)
print("Creating power.csv with realistic power values...")
print("="*50)

# Create power.csv with realistic assignments
power_csv = Path("test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer/power.csv")

with open(power_csv, 'w') as f:
    f.write("Designator,Power\n")
    
    for ref in sorted(refs):
        # Assign realistic power based on component type
        if ref.startswith('U'):
            power = 2.0  # ICs: 2W
        elif ref.startswith('R'):
            power = 0.25  # Resistors: 0.25W
        elif ref.startswith('C'):
            power = 0.0  # Capacitors: 0W (passive)
        elif ref.startswith('D') or ref.startswith('LED'):
            power = 0.5  # Diodes/LEDs: 0.5W
        elif ref.startswith('P') or ref.startswith('J'):
            power = 0.0  # Connectors: 0W
        elif ref.startswith('Q'):
            power = 1.0  # Transistors: 1W
        else:
            power = 0.1  # Other: 0.1W
        
        f.write(f"{ref},{power}\n")

print(f"✓ Created: {power_csv}")
print(f"\nSample entries:")
with open(power_csv, 'r') as f:
    lines = f.readlines()
    for line in lines[:15]:
        print(f"  {line.strip()}")
    if len(lines) > 15:
        print(f"  ... and {len(lines)-15} more")
