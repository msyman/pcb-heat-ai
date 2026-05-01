from kicad_parser import KiCadParser

parser = KiCadParser(256)
data = parser.parse_kicad_project(
    'test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer',
    'test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer/power.csv'
)

# Check component positions in pixels
width_mm = data['board_outline']['width_mm']
height_mm = data['board_outline']['height_mm']
grid_size = 256

print(f"Board: {width_mm:.1f}mm × {height_mm:.1f}mm")
print(f"Grid: {grid_size}×{grid_size} pixels")
print(f"\nComponent positions (in grid pixels):")

x_positions = []
y_positions = []

for comp in data['component_list']:
    x_grid = comp['x_mm'] / width_mm * grid_size
    y_grid = comp['y_mm'] / height_mm * grid_size
    x_positions.append(x_grid)
    y_positions.append(y_grid)
    
    if x_grid > grid_size or y_grid > grid_size:
        print(f"  ⚠️  {comp['reference']}: ({x_grid:.0f}, {y_grid:.0f}) - OUTSIDE GRID!")

print(f"\nComponent range:")
print(f"  X: {min(x_positions):.0f} to {max(x_positions):.0f} pixels (grid max: {grid_size})")
print(f"  Y: {min(y_positions):.0f} to {max(y_positions):.0f} pixels (grid max: {grid_size})")
print(f"\n⚠️  Components extending beyond grid: {sum(1 for x in x_positions if x > grid_size)} in X, {sum(1 for y in y_positions if y > grid_size)} in Y")
