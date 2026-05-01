import re

# Load the PCB file
with open('test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer/pic_programmer.kicad_pcb', 'r', encoding='utf-8') as f:
    content = f.read()

# Count filled_polygon occurrences
total_filled = content.count('(filled_polygon')
print(f"Total (filled_polygon occurrences: {total_filled}")

# Test balanced parentheses matching
i = 0
zones_found = 0
total_points = 0
layers_found = []

while True:
    start = content.find('(filled_polygon', i)
    if start == -1:
        break
    
    # Find matching close paren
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
        print(f"ERROR: Unmatched parentheses at position {start}")
        break
    
    block = content[start:end]
    
    # Extract layer
    layer_match = re.search(r'\(layer\s+"([^"]+)"\)', block)
    if layer_match:
        layer = layer_match.group(1)
        layers_found.append(layer)
        
        # Count xy points
        xy_count = len(re.findall(r'\(xy\s+[-\d.]+\s+[-\d.]+\)', block))
        
        print(f"Zone {zones_found + 1}: layer={layer}, points={xy_count}")
        
        if layer.endswith('.Cu'):
            zones_found += 1
            total_points += xy_count
    
    i = end

print(f"\nSummary:")
print(f"  Copper zones found: {zones_found}")
print(f"  Total points: {total_points}")
print(f"  Layers: {set(layers_found)}")
