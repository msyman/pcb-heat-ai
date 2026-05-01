"""
Test parsing with layer-aware rendering
See if we can get higher coverage by properly counting F.Cu and B.Cu
"""
import re
from PIL import Image, ImageDraw
import numpy as np

with open('test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer/pic_programmer.kicad_pcb', 'r', encoding='utf-8') as f:
    content = f.read()

# Get board dimensions and origin
edge_pattern = r'\(gr_line\s+\(start\s+([-\d.]+)\s+([-\d.]+)\)\s+\(end\s+([-\d.]+)\s+([-\d.]+)\).*?Edge\.Cuts'
x_coords = []
y_coords = []
for match in re.finditer(edge_pattern, content, re.DOTALL):
    x1, y1, x2, y2 = map(float, match.groups())
    x_coords.extend([x1, x2])
    y_coords.extend([y1, y2])

width_mm = max(x_coords) - min(x_coords)
height_mm = max(y_coords) - min(y_coords)
origin_x, origin_y = min(x_coords), min(y_coords)

print(f"Board: {width_mm:.1f}mm × {height_mm:.1f}mm")
print(f"Origin: ({origin_x:.1f}, {origin_y:.1f})")

grid_size = 256
scale_x = (grid_size * 4) / width_mm
scale_y = (grid_size * 4) / height_mm

# Create separate layers
img_front = Image.new('L', (grid_size * 4, grid_size * 4), 0)
img_back = Image.new('L', (grid_size * 4, grid_size * 4), 0)
draw_front = ImageDraw.Draw(img_front)
draw_back = ImageDraw.Draw(img_back)

print("\n=== PARSING FRONT COPPER (F.Cu) ===")

# F.Cu segments
segment_pattern = r'\(segment\s+\(start\s+([-\d.]+)\s+([-\d.]+)\)\s+\(end\s+([-\d.]+)\s+([-\d.]+)\)\s+\(width\s+([-\d.]+)\).*?\(layer\s+"([^"]+)"\)'
f_segments = 0
b_segments = 0
for match in re.finditer(segment_pattern, content, re.DOTALL):
    x1, y1, x2, y2, width, layer = match.groups()
    x1, y1, x2, y2, width = map(float, [x1, y1, x2, y2, width])
    
    x1 -= origin_x
    y1 -= origin_y
    x2 -= origin_x
    y2 -= origin_y
    
    px1, py1 = int(x1 * scale_x), int(y1 * scale_y)
    px2, py2 = int(x2 * scale_x), int(y2 * scale_y)
    line_width = max(1, int(width * scale_x))
    
    if layer == 'F.Cu':
        draw_front.line([(px1, py1), (px2, py2)], fill=255, width=line_width)
        f_segments += 1
    elif layer == 'B.Cu':
        draw_back.line([(px1, py1), (px2, py2)], fill=255, width=line_width)
        b_segments += 1

print(f"  Traces: {f_segments}")

# Through-hole pads (appear on BOTH layers)
pad_pattern = r'\(pad\s+"[^"]*"\s+thru_hole.*?\(at\s+([-\d.]+)\s+([-\d.]+).*?\(size\s+([-\d.]+)\s+([-\d.]+)\)'
th_pads = 0
for match in re.finditer(pad_pattern, content, re.DOTALL):
    x, y, width, height = map(float, match.groups()[:4])
    x -= origin_x
    y -= origin_y
    px, py = int(x * scale_x), int(y * scale_y)
    pw, ph = max(2, int(width * scale_x / 2)), max(2, int(height * scale_y / 2))
    
    # Draw on BOTH layers!
    draw_front.ellipse([(px - pw, py - ph), (px + pw, py + ph)], fill=255)
    draw_back.ellipse([(px - pw, py - ph), (px + pw, py + ph)], fill=255)
    th_pads += 1

print(f"  Through-hole pads: {th_pads} (on both layers)")

# SMD pads on F.Cu
smd_pattern = r'\(pad\s+"[^"]*"\s+smd.*?\(at\s+([-\d.]+)\s+([-\d.]+).*?\(size\s+([-\d.]+)\s+([-\d.]+)\).*?\(layers\s+"F\.Cu"'
f_smd = 0
for match in re.finditer(smd_pattern, content, re.DOTALL):
    x, y, width, height = map(float, match.groups()[:4])
    x -= origin_x
    y -= origin_y
    px, py = int(x * scale_x), int(y * scale_y)
    pw, ph = max(2, int(width * scale_x / 2)), max(2, int(height * scale_y / 2))
    
    draw_front.ellipse([(px - pw, py - ph), (px + pw, py + ph)], fill=255)
    f_smd += 1

print(f"  SMD pads: {f_smd}")

print("\n=== PARSING BACK COPPER (B.Cu) ===")
print(f"  Traces: {b_segments}")

# B.Cu zones
i = 0
b_zones = 0
b_zone_points = 0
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
    layer_match = re.search(r'\(layer\s+"([^"]+)"\)', block)
    if layer_match and layer_match.group(1) == 'B.Cu':
        xy_pattern = r'\(xy\s+([-\d.]+)\s+([-\d.]+)\)'
        points = []
        for xy_match in re.finditer(xy_pattern, block):
            x, y = map(float, xy_match.groups())
            x -= origin_x
            y -= origin_y
            px, py = int(x * scale_x), int(y * scale_y)
            px = max(0, min(grid_size * 4 - 1, px))
            py = max(0, min(grid_size * 4 - 1, py))
            points.append((px, py))
        
        if len(points) >= 3:
            if len(points) > 1000:
                simplified = points[::max(1, len(points)//500)]
            else:
                simplified = points
            
            try:
                draw_back.polygon(simplified, fill=255, outline=255)
                b_zones += 1
                b_zone_points += len(points)
            except:
                pass
    
    i = end

print(f"  Zones: {b_zones} ({b_zone_points} points)")
print(f"  Through-hole pads: {th_pads} (on both layers)")

# Combine layers
img_front_resized = img_front.resize((grid_size, grid_size), Image.Resampling.LANCZOS)
img_back_resized = img_back.resize((grid_size, grid_size), Image.Resampling.LANCZOS)

copper_front = np.array(img_front_resized) / 255.0
copper_back = np.array(img_back_resized) / 255.0

# Combined copper (max of both layers)
copper_combined = np.maximum(copper_front, copper_back)

print(f"\n=== COPPER COVERAGE ===")
print(f"  Front (F.Cu): {copper_front.mean()*100:.1f}%")
print(f"  Back (B.Cu): {copper_back.mean()*100:.1f}%")
print(f"  Combined (max): {copper_combined.mean()*100:.1f}%")

# Save comparison
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(copper_front, cmap='copper', origin='lower')
axes[0].set_title(f'Front Copper (F.Cu)\nCoverage: {copper_front.mean()*100:.1f}%')

axes[1].imshow(copper_back, cmap='copper', origin='lower')
axes[1].set_title(f'Back Copper (B.Cu)\nCoverage: {copper_back.mean()*100:.1f}%')

axes[2].imshow(copper_combined, cmap='copper', origin='lower')
axes[2].set_title(f'Combined Copper\nCoverage: {copper_combined.mean()*100:.1f}%')

plt.tight_layout()
plt.savefig('layer_comparison.png', dpi=150, bbox_inches='tight')
print("\nSaved: layer_comparison.png")
