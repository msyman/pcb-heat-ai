"""Debug copper parsing"""
import re

content = open('test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer/pic_programmer.kicad_pcb', 'r', encoding='utf-8').read()

# Check what layers segments are on
segment_pattern = r'\(segment.*?\(layer\s+"([^"]+)".*?\)'
layers = {}
for match in re.finditer(segment_pattern, content, re.DOTALL):
    layer = match.group(1)
    layers[layer] = layers.get(layer, 0) + 1

print("Segments by layer:")
for layer, count in sorted(layers.items()):
    print(f"  {layer}: {count}")

# Check our current pattern
current_pattern = r'\(segment\s+\(start\s+([-\d.]+)\s+([-\d.]+)\)\s+\(end\s+([-\d.]+)\s+([-\d.]+)\)\s+\(width\s+([-\d.]+)\)'
matches = len(re.findall(current_pattern, content))
print(f"\nOur pattern matches: {matches}/370 segments")

# Show a sample segment
sample = re.search(r'\(segment.*?\n.*?\n.*?\n.*?\)', content, re.DOTALL)
if sample:
    print(f"\nSample segment:\n{sample.group(0)}")
