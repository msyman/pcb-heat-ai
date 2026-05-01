import re
from PIL import Image, ImageDraw
import numpy as np

# Load PCB
with open('test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer/pic_programmer.kicad_pcb', 'r', encoding='utf-8') as f:
    content = f.read()

# Get correct dimensions
edge_pattern = r'\(gr_line\s+\(start\s+([-\d.]+)\s+([-\d.]+)\)\s+\(end\s+([-\d.]+)\s+([-\d.]+)\).*?Edge\.Cuts'
x_coords = []
y_coords = []
for match in re.finditer(edge_pattern, content, re.DOTALL):
    x1, y1, x2, y2 = map(float, match.groups())
    x_coords.extend([x1, x2])
    y_coords.extend([y1, y2])

width_mm = max(x_coords) - min(x_coords)
height_mm = max(y_coords) - min(y_coords)
min_x, min_y = min(x_coords), min(y_coords)

print(f"Board: {width_mm:.1f}mm × {height_mm:.1f}mm")
print(f"Origin: ({min_x:.1f}, {min_y:.1f})")

# Create high-res image
grid_size = 256
scale_x = (grid_size * 4) / width_mm
scale_y = (grid_size * 4) / height_mm

img = Image.new('L', (grid_size * 4, grid_size * 4), 0)
draw = ImageDraw.Draw(img)

# Parse zones with proper offset
i = 0
zone_count = 0
while True:
    start = content.find('(filled_polygon', i)
    if start == -1:
        break
    
    depth = 0
    pos = start
    while pos < len(content):
        if content[pos] == '(':
            depth += 1
        elif content[pos] == ')':
            depth -= 1
            if depth == 0:
                end = pos + 1
                break
        pos += 1
    else:
        break
    
    block = content[start:end]
    
    # Extract layer
    layer_match = re.search(r'\(layer\s+"([^"]+)"\)', block)
    if not layer_match or not layer_match.group(1).endswith('.Cu'):
        i = end
        continue
    
    # Extract points with OFFSET correction
    xy_pattern = r'\(xy\s+([-\d.]+)\s+([-\d.]+)\)'
    points = []
    for xy_match in re.finditer(xy_pattern, block):
        x, y = map(float, xy_match.groups())
        # Apply offset so origin is at (0, 0)
        x_rel = x - min_x
        y_rel = y - min_y
        px = int(x_rel * scale_x)
        py = int(y_rel * scale_y)
        px = max(0, min(grid_size * 4 - 1, px))
        py = max(0, min(grid_size * 4 - 1, py))
        points.append((px, py))
    
    if len(points) >= 3:
        if len(points) > 1000:
            simplified = points[::max(1, len(points)//500)]
        else:
            simplified = points
        
        try:
            draw.polygon(simplified, fill=255, outline=255)
            zone_count += 1
            print(f"  Zone {zone_count}: {len(points)} points ({len(simplified)} simplified)")
        except Exception as e:
            print(f"  Zone {zone_count} FAILED: {e}")
    
    i = end

# Resize
img_resized = img.resize((grid_size, grid_size), Image.Resampling.LANCZOS)
copper_map = np.array(img_resized) / 255.0

coverage = copper_map.mean()
print(f"\nZone-only coverage: {coverage*100:.1f}%")

# Save visualization
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 8))
plt.imshow(copper_map, cmap='copper', origin='lower')
plt.title(f'Zones Only: {coverage*100:.1f}% coverage')
plt.colorbar(label='Copper')
plt.savefig('zones_only_test.png', dpi=150, bbox_inches='tight')
print("Saved: zones_only_test.png")
