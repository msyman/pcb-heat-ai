import re

with open('test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer/pic_programmer.kicad_pcb', 'r', encoding='utf-8') as f:
    content = f.read()

# Find Edge.Cuts features
edge_lines = re.findall(r'\(gr_line\s+\(start\s+([-\d.]+)\s+([-\d.]+)\)\s+\(end\s+([-\d.]+)\s+([-\d.]+)\).*?Edge\.Cuts', content, re.DOTALL)
edge_rects = re.findall(r'\(gr_rect\s+\(start\s+([-\d.]+)\s+([-\d.]+)\)\s+\(end\s+([-\d.]+)\s+([-\d.]+)\).*?Edge\.Cuts', content, re.DOTALL)

print(f"Edge.Cuts lines: {len(edge_lines)}")
print(f"Edge.Cuts rects: {len(edge_rects)}")

all_x = []
all_y = []

for line in edge_lines:
    x1, y1, x2, y2 = map(float, line)
    all_x.extend([x1, x2])
    all_y.extend([y1, y2])

for rect in edge_rects:
    x1, y1, x2, y2 = map(float, rect)
    all_x.extend([x1, x2])
    all_y.extend([y1, y2])

if all_x:
    width = max(all_x) - min(all_x)
    height = max(all_y) - min(all_y)
    print(f"\nBoard dimensions from Edge.Cuts:")
    print(f"  X range: {min(all_x):.2f} to {max(all_x):.2f} mm ({width:.2f}mm wide)")
    print(f"  Y range: {min(all_y):.2f} to {max(all_y):.2f} mm ({height:.2f}mm tall)")
else:
    print("No Edge.Cuts found!")

# Check zone coordinates
zone_pattern = r'\(filled_polygon.*?\(pts\s+(.*?)\)\s*\)'
zones = list(re.finditer(zone_pattern, content, re.DOTALL))

print(f"\nZone analysis:")
for i, match in enumerate(zones[:1]):  # Just check first zone
    pts_str = match.group(1)
    xy_matches = re.findall(r'\(xy\s+([-\d.]+)\s+([-\d.]+)\)', pts_str)
    if xy_matches:
        xs = [float(x) for x, y in xy_matches]
        ys = [float(y) for x, y in xy_matches]
        print(f"  Zone {i+1}:")
        print(f"    X range: {min(xs):.2f} to {max(xs):.2f} mm")
        print(f"    Y range: {min(ys):.2f} to {max(ys):.2f} mm")
        print(f"    Points: {len(xy_matches)}")
