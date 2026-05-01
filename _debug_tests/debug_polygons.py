"""Check filled polygon structure"""
import re

content = open('test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer/pic_programmer.kicad_pcb', 'r', encoding='utf-8').read()

# Find a sample filled polygon
sample = re.search(r'\(filled_polygon[^\)]*\(layer[^\)]*\).*?\(pts.*?\).*?\)', content, re.DOTALL)
if sample:
    text = sample.group(0)
    # Truncate for readability
    if len(text) > 500:
        text = text[:500] + "..."
    print("Sample filled_polygon:")
    print(text)
    print()

# Check layer distribution
filled_pattern = r'\(filled_polygon[^\)]*\(layer\s+"([^"]+)"'
layers = {}
for match in re.finditer(filled_pattern, content):
    layer = match.group(1)
    layers[layer] = layers.get(layer, 0) + 1

print("\nFilled polygons by layer:")
for layer, count in sorted(layers.items()):
    print(f"  {layer}: {count}")

# Count points in filled polygons
zone_pattern = r'\(filled_polygon.*?\(pts\s+((?:\(xy\s+[-\d.]+\s+[-\d.]+\)\s*)+)\)'
total_points = 0
for match in re.finditer(zone_pattern, content, re.DOTALL):
    pts_str = match.group(1)
    xy_pattern = r'\(xy\s+([-\d.]+)\s+([-\d.]+)\)'
    points = len(re.findall(xy_pattern, pts_str))
    total_points += points
    print(f"  Polygon with {points} points")

print(f"\nTotal points in all polygons: {total_points}")
