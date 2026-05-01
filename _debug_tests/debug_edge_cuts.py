import re

with open('test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer/pic_programmer.kicad_pcb', 'r', encoding='utf-8') as f:
    content = f.read()

# Test the exact regex from the parser
edge_pattern = r'\(gr_line\s+\(start\s+([-\d.]+)\s+([-\d.]+)\)\s+\(end\s+([-\d.]+)\s+([-\d.]+)\).*?Edge\.Cuts'

matches = list(re.finditer(edge_pattern, content))
print(f"Matches found: {len(matches)}")

x_coords = []
y_coords = []

for i, match in enumerate(matches):
    x1, y1, x2, y2 = map(float, match.groups())
    print(f"  Line {i+1}: ({x1}, {y1}) → ({x2}, {y2})")
    x_coords.extend([x1, x2])
    y_coords.extend([y1, y2])

if x_coords:
    width = max(x_coords) - min(x_coords)
    height = max(y_coords) - min(y_coords)
    print(f"\nCalculated dimensions:")
    print(f"  Width: {width:.2f}mm")
    print(f"  Height: {height:.2f}mm")
else:
    print("\nFALLBACK: 100mm × 100mm")
