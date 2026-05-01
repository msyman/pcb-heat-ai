import re

with open('test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer/pic_programmer.kicad_pcb', 'r', encoding='utf-8') as f:
    content = f.read()

# Count copper features by layer
print("=== COPPER FEATURES BY LAYER ===\n")

# Segments
segment_pattern = r'\(segment.*?\(layer\s+"([^"]+)".*?\)'
segments_by_layer = {}
for match in re.finditer(segment_pattern, content, re.DOTALL):
    layer = match.group(1)
    segments_by_layer[layer] = segments_by_layer.get(layer, 0) + 1

print("Segments (traces):")
for layer, count in sorted(segments_by_layer.items()):
    if '.Cu' in layer:
        print(f"  {layer}: {count}")

# Zones
print("\nZones (filled polygons):")
i = 0
zones_by_layer = {}
while True:
    start = content.find('(zone', i)
    if start == -1:
        break
    
    # Find the layer for this zone
    end = content.find('(filled_polygon', start)
    if end == -1:
        break
    
    zone_header = content[start:end]
    layer_match = re.search(r'\(layer\s+"([^"]+)"\)', zone_header)
    if layer_match:
        layer = layer_match.group(1)
        if '.Cu' in layer:
            zones_by_layer[layer] = zones_by_layer.get(layer, 0) + 1
    
    i = end + 1

for layer, count in sorted(zones_by_layer.items()):
    print(f"  {layer}: {count}")

# Count filled_polygon blocks
print("\nFilled polygon blocks:")
i = 0
filled_by_layer = {}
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
    if layer_match:
        layer = layer_match.group(1)
        if '.Cu' in layer:
            # Count points
            xy_count = len(re.findall(r'\(xy\s+[-\d.]+\s+[-\d.]+\)', block))
            if layer not in filled_by_layer:
                filled_by_layer[layer] = {'count': 0, 'total_points': 0}
            filled_by_layer[layer]['count'] += 1
            filled_by_layer[layer]['total_points'] += xy_count
    
    i = end

for layer, data in sorted(filled_by_layer.items()):
    print(f"  {layer}: {data['count']} polygons, {data['total_points']} points total")

# Vias (connect all layers)
via_count = len(re.findall(r'\(via\s+\(at', content))
print(f"\nVias: {via_count} (connect all copper layers)")

# Pads by layer
print("\nPads:")
pad_pattern = r'\(pad\s+"[^"]*".*?\(layers\s+([^)]+)\)'
pads_by_layer = {}
for match in re.finditer(pad_pattern, content, re.DOTALL):
    layers_str = match.group(1)
    # Parse layer list like "F.Cu" "F.Paste" "F.Mask" or "*.Cu" "*.Mask"
    if '"F.Cu"' in layers_str:
        pads_by_layer['F.Cu'] = pads_by_layer.get('F.Cu', 0) + 1
    if '"B.Cu"' in layers_str:
        pads_by_layer['B.Cu'] = pads_by_layer.get('B.Cu', 0) + 1
    if '"*.Cu"' in layers_str:
        pads_by_layer['Through-hole (all layers)'] = pads_by_layer.get('Through-hole (all layers)', 0) + 1

for layer, count in sorted(pads_by_layer.items()):
    print(f"  {layer}: {count}")

print("\n=== ANALYSIS ===")
print("This is a 2-layer board with:")
print("  - Back copper (B.Cu): Heavy ground plane with zones")
print("  - Front copper (F.Cu): Traces, pads, and routing")
print("  - Through-hole pads connecting both layers")
