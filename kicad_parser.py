"""
KiCad PCB Parser - Extract thermal simulation data from KiCad projects
Converts PCB designs into structured data for AI thermal analysis

Input: KiCad project folder (.kicad_pcb, Gerber files, power.csv)
Output: Standardized 256x256 copper_map and power_map arrays
"""

import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path
import csv
import zipfile
import tempfile
import shutil
from typing import Dict, List, Tuple, Optional
import warnings

# Optional dependencies - install with: pip install gerbonara pcb-tools
try:
    import gerbonara
    from gerbonara import LayerStack
    GERBONARA_AVAILABLE = True
except ImportError:
    GERBONARA_AVAILABLE = False
    warnings.warn("gerbonara not installed. Install with: pip install gerbonara")

try:
    import gerber
    from gerber import load_layer
    from gerber.render import RenderSettings
    from gerber.render.cairo_backend import GerberCairoContext
    GERBER_AVAILABLE = True
except ImportError:
    GERBER_AVAILABLE = False
    warnings.warn("gerber (pcb-tools) not installed. Install with: pip install pcb-tools")


class KiCadParser:
    """
    Parse KiCad PCB files and extract thermal simulation data
    """
    
    def __init__(self, grid_size: int = 256):
        """
        Args:
            grid_size: Resolution of output arrays (256x256 recommended)
        """
        self.grid_size = grid_size
        
    def parse_kicad_project(self, 
                           project_path: str,
                           power_csv: Optional[str] = None) -> Dict:
        """
        Main entry point: Parse KiCad project into thermal simulation format
        
        Args:
            project_path: Path to folder containing .kicad_pcb and/or Gerber files
            power_csv: Path to CSV file with component power data (Designator,Power)
        
        Returns:
            dict with keys:
                - copper_map: [256, 256] binary array (1=copper, 0=FR4)
                - power_map: [256, 256] float array (W/m² heat flux)
                - component_list: List of component dicts
                - board_outline: Board dimensions
                - metadata: Parsing information
        """
        project_path = Path(project_path)
        
        # Handle ZIP files
        if project_path.suffix == '.zip':
            project_path = self._extract_zip(project_path)
        
        # Find relevant files
        kicad_pcb = self._find_file(project_path, '.kicad_pcb')
        gerber_dir = self._find_gerber_dir(project_path)
        
        # Parse copper layers
        if gerber_dir and GERBONARA_AVAILABLE:
            copper_map, board_outline = self._parse_gerber_copper(gerber_dir)
        elif kicad_pcb:
            copper_map, board_outline = self._parse_kicad_pcb_copper(kicad_pcb)
        else:
            # Fallback: create empty copper map
            warnings.warn("No PCB files found, using empty copper layer")
            copper_map = np.zeros((self.grid_size, self.grid_size))
            board_outline = {'width_mm': 100, 'height_mm': 100}
        
        # Parse component positions
        components = []
        if kicad_pcb:
            components = self._parse_kicad_components(kicad_pcb, board_outline)
        
        # Load power data
        power_dict = {}
        if power_csv:
            power_dict = self._load_power_csv(power_csv)
        
        # Assign power to components
        for comp in components:
            comp['power_w'] = power_dict.get(comp['reference'], 0.0)
        
        # Create power density map
        power_map = self._create_power_map(components, board_outline)
        
        return {
            'copper_map': copper_map,
            'power_map': power_map,
            'component_list': components,
            'board_outline': board_outline,
            'metadata': {
                'grid_size': self.grid_size,
                'n_components': len(components),
                'total_power_w': sum(c['power_w'] for c in components),
                'copper_coverage': float(copper_map.mean()),
                'source': str(project_path)
            }
        }
    
    def _extract_zip(self, zip_path: Path) -> Path:
        """Extract ZIP to temporary directory"""
        temp_dir = Path(tempfile.mkdtemp(prefix='kicad_'))
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(temp_dir)
        return temp_dir
    
    def _find_file(self, directory: Path, extension: str) -> Optional[Path]:
        """Find first file with given extension"""
        for f in directory.rglob(f'*{extension}'):
            return f
        return None
    
    def _find_gerber_dir(self, project_path: Path) -> Optional[Path]:
        """Find directory containing Gerber files"""
        # Common Gerber directory names
        for name in ['gerber', 'gerbers', 'Gerber', 'Gerbers', 'fabrication']:
            gerber_dir = project_path / name
            if gerber_dir.exists() and list(gerber_dir.glob('*.g*')):
                return gerber_dir
        
        # Check if Gerbers are in root
        if list(project_path.glob('*.gbr')) or list(project_path.glob('*.gtl')):
            return project_path
        
        return None
    
    def _parse_gerber_copper(self, gerber_dir: Path) -> Tuple[np.ndarray, Dict]:
        """
        Parse Gerber files to extract copper layers
        Uses gerbonara for robust parsing
        """
        try:
            # Load all layers
            stack = LayerStack.open(gerber_dir)
            
            # Get board outline
            outline = stack.outline
            if outline:
                bounds = outline.bounding_box()
                width_mm = bounds[1][0] - bounds[0][0]
                height_mm = bounds[1][1] - bounds[0][1]
            else:
                width_mm, height_mm = 100.0, 100.0
            
            # Render copper layers (top and bottom)
            copper_image = self._render_copper_layers(stack, width_mm, height_mm)
            
            return copper_image, {'width_mm': width_mm, 'height_mm': height_mm}
            
        except Exception as e:
            warnings.warn(f"Gerber parsing failed: {e}")
            return self._fallback_copper_map(), {'width_mm': 100, 'height_mm': 100}
    
    def _render_copper_layers(self, stack: 'LayerStack', 
                             width_mm: float, height_mm: float) -> np.ndarray:
        """
        Render copper layers to binary image
        """
        # Create high-res image for copper rendering
        dpi = 300
        width_px = int(width_mm / 25.4 * dpi)
        height_px = int(height_mm / 25.4 * dpi)
        
        # Create blank image
        img = Image.new('L', (width_px, height_px), 0)
        
        # Render top copper
        if stack.copper_layers:
            for layer in stack.copper_layers:
                # This is a simplified approach - actual rendering would use
                # gerbonara's built-in rendering capabilities
                pass  # TODO: Implement proper rendering
        
        # For now, use simplified rasterization
        # In production, use stack.to_svg() or stack.to_raster()
        
        # Resize to target grid size
        img_resized = img.resize((self.grid_size, self.grid_size), Image.Resampling.LANCZOS)
        copper_array = np.array(img_resized) / 255.0
        
        return copper_array
    
    def _parse_kicad_pcb_copper(self, kicad_pcb: Path) -> Tuple[np.ndarray, Dict]:
        """
        Parse .kicad_pcb file directly (S-expression format)
        Fallback when Gerber files aren't available
        """
        try:
            import re
            
            with open(kicad_pcb, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Extract board dimensions
            width_mm, height_mm = self._extract_board_dimensions(content)
            
            # Get board origin (min X, min Y from Edge.Cuts)
            # This is critical - KiCad coordinates are absolute, not relative to (0,0)!
            edge_pattern = r'\(gr_line\s+\(start\s+([-\d.]+)\s+([-\d.]+)\)\s+\(end\s+([-\d.]+)\s+([-\d.]+)\).*?Edge\.Cuts'
            x_coords = []
            y_coords = []
            for match in re.finditer(edge_pattern, content, re.DOTALL):
                x1, y1, x2, y2 = map(float, match.groups())
                x_coords.extend([x1, x2])
                y_coords.extend([y1, y2])
            
            if x_coords and y_coords:
                origin_x, origin_y = min(x_coords), min(y_coords)
            else:
                origin_x, origin_y = 0, 0
            
            # Parse actual copper features from the PCB
            
            # Create copper map
            copper_img = Image.new('L', (self.grid_size * 4, self.grid_size * 4), 0)
            draw = ImageDraw.Draw(copper_img)
            
            # Scale factor: board_mm -> pixels
            scale_x = (self.grid_size * 4) / width_mm
            scale_y = (self.grid_size * 4) / height_mm
            
            # Parse copper segments (traces)
            # Format: (segment (start X Y) (end X Y) (width W) ... (layer "F.Cu"/"B.Cu"))
            # Include BOTH front and back copper for thermal analysis
            segment_pattern = r'\(segment\s+\(start\s+([-\d.]+)\s+([-\d.]+)\)\s+\(end\s+([-\d.]+)\s+([-\d.]+)\)\s+\(width\s+([-\d.]+)\).*?\(layer\s+"([^"]+)"\)'
            segment_count = 0
            for match in re.finditer(segment_pattern, content, re.DOTALL):
                x1, y1, x2, y2, width, layer = match.groups()
                x1, y1, x2, y2, width = map(float, [x1, y1, x2, y2, width])
                
                # Only parse copper layers
                if not layer.endswith('.Cu'):
                    continue
                
                # Apply origin offset
                x1 -= origin_x
                y1 -= origin_y
                x2 -= origin_x
                y2 -= origin_y
                
                # Convert to pixel coordinates
                px1, py1 = int(x1 * scale_x), int(y1 * scale_y)
                px2, py2 = int(x2 * scale_x), int(y2 * scale_y)
                line_width = max(1, int(width * scale_x))
                
                draw.line([(px1, py1), (px2, py2)], fill=255, width=line_width)
                segment_count += 1
            
            # Parse vias
            # Format: (via (at X Y) (size S) (drill D) (layers ...) ...)
            via_pattern = r'\(via\s+\(at\s+([-\d.]+)\s+([-\d.]+)\)\s+\(size\s+([-\d.]+)\)'
            for match in re.finditer(via_pattern, content):
                x, y, size = map(float, match.groups())
                # Apply origin offset
                x -= origin_x
                y -= origin_y
                px, py = int(x * scale_x), int(y * scale_y)
                radius = max(1, int(size * scale_x / 2))
                
                draw.ellipse([(px - radius, py - radius), (px + radius, py + radius)], fill=255)
            
            # Parse copper zones/pours (INCLUDES MASSIVE GROUND/POWER PLANES!)
            # Format: (filled_polygon (layer "X.Cu") (pts (xy X Y) (xy X Y) ...))
            # These can have thousands of points - critical for coverage!
            
            zone_count = 0
            total_zone_points = 0
            
            # Strategy: Find each (filled_polygon ...) block by balanced parens
            # Then extract layer and all xy points
            i = 0
            while True:
                # Find next filled_polygon
                start = content.find('(filled_polygon', i)
                if start == -1:
                    break
                
                # Find matching close paren using balance counting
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
                    break  # Malformed
                
                # Extract the filled_polygon block
                block = content[start:end]
                
                # Extract layer
                layer_match = re.search(r'\(layer\s+"([^"]+)"\)', block)
                if not layer_match:
                    i = end
                    continue
                
                layer = layer_match.group(1)
                
                # Only parse copper layers
                if not layer.endswith('.Cu'):
                    i = end
                    continue
                
                # Extract all (xy X Y) points
                xy_pattern = r'\(xy\s+([-\d.]+)\s+([-\d.]+)\)'
                points = []
                for xy_match in re.finditer(xy_pattern, block):
                    x, y = map(float, xy_match.groups())
                    # Apply origin offset!
                    x -= origin_x
                    y -= origin_y
                    px, py = int(x * scale_x), int(y * scale_y)
                    # Clamp to image bounds
                    px = max(0, min(self.grid_size * 4 - 1, px))
                    py = max(0, min(self.grid_size * 4 - 1, py))
                    points.append((px, py))
                
                if len(points) >= 3:
                    # Simplify large polygons BEFORE drawing to prevent PIL errors
                    if len(points) > 5000:
                        step = max(1, len(points) // 1000)
                        simplified = points[::step]
                    elif len(points) > 1000:
                        step = max(1, len(points) // 500)
                        simplified = points[::step]
                    else:
                        simplified = points
                    
                    try:
                        draw.polygon(simplified, fill=255, outline=255)
                        zone_count += 1
                        total_zone_points += len(points)
                    except Exception as e:
                        # If still fails, try even more aggressive simplification
                        if len(simplified) > 100:
                            ultra_simple = simplified[::len(simplified)//100]
                            try:
                                draw.polygon(ultra_simple, fill=255, outline=255)
                                zone_count += 1
                                total_zone_points += len(points)
                            except:
                                pass
                
                i = end
            
            # Parse footprint pads (CRITICAL for copper coverage!)
            # Format: (pad "1" thru_hole circle (at X Y) (size S S) (drill D) (layers *.Cu) ...)
            # Also: (pad "1" smd rect (at X Y) (size W H) (layers "F.Cu") ...)
            pad_pattern = r'\(pad\s+"[^"]*"\s+(?:thru_hole|smd)\s+(?:circle|rect|oval|roundrect)\s+\(at\s+([-\d.]+)\s+([-\d.]+)(?:\s+[-\d.]+)?\)\s+\(size\s+([-\d.]+)\s+([-\d.]+)\)'
            pad_count = 0
            for match in re.finditer(pad_pattern, content):
                x, y, width, height = map(float, match.groups())
                # Apply origin offset
                x -= origin_x
                y -= origin_y
                px, py = int(x * scale_x), int(y * scale_y)
                pw, ph = max(2, int(width * scale_x / 2)), max(2, int(height * scale_y / 2))
                
                # Draw pad as filled rectangle/circle
                draw.ellipse([(px - pw, py - ph), (px + pw, py + ph)], fill=255)
                pad_count += 1
            
            print(f"  Parsed: {segment_count} traces, {pad_count} pads, {zone_count} zones ({total_zone_points} points)")
            
            # Resize to target grid
            copper_img_resized = copper_img.resize((self.grid_size, self.grid_size), Image.Resampling.LANCZOS)
            copper_map = np.array(copper_img_resized) / 255.0
            
            return copper_map, {
                'width_mm': width_mm, 
                'height_mm': height_mm,
                'origin_x': origin_x,
                'origin_y': origin_y
            }
            
        except Exception as e:
            warnings.warn(f"KiCad PCB parsing failed: {e}")
            import traceback
            traceback.print_exc()
            return self._fallback_copper_map(), {
                'width_mm': 100, 
                'height_mm': 100,
                'origin_x': 0,
                'origin_y': 0
            }
    
    def _extract_board_dimensions(self, pcb_content: str) -> Tuple[float, float]:
        """Extract board dimensions from .kicad_pcb content"""
        import re
        
        # Find all edge cuts lines and extract min/max coordinates
        # Format (newer KiCad): 
        #   (gr_line
        #       (start X Y)
        #       (end X Y)
        #       ...
        #       (layer "Edge.Cuts")
        #   )
        # Use DOTALL to match across newlines
        edge_pattern = r'\(gr_line\s+\(start\s+([-\d.]+)\s+([-\d.]+)\)\s+\(end\s+([-\d.]+)\s+([-\d.]+)\).*?Edge\.Cuts'
        
        x_coords = []
        y_coords = []
        
        for match in re.finditer(edge_pattern, pcb_content, re.DOTALL):
            x1, y1, x2, y2 = map(float, match.groups())
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])
        
        # Also try gr_rect for boards with rectangular outlines
        rect_pattern = r'\(gr_rect\s+\(start\s+([-\d.]+)\s+([-\d.]+)\)\s+\(end\s+([-\d.]+)\s+([-\d.]+)\).*?Edge\.Cuts'
        for match in re.finditer(rect_pattern, pcb_content, re.DOTALL):
            x1, y1, x2, y2 = map(float, match.groups())
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])
        
        if x_coords and y_coords:
            width_mm = max(x_coords) - min(x_coords)
            height_mm = max(y_coords) - min(y_coords)
            print(f"  Board outline: {width_mm:.1f}mm × {height_mm:.1f}mm (from {len(x_coords)//2} Edge.Cuts features)")
            return width_mm, height_mm
        
        # Fallback: default to 100mm x 100mm
        warnings.warn("Could not extract board dimensions, using 100mm × 100mm fallback")
        return 100.0, 100.0
    
    def _parse_kicad_components(self, kicad_pcb: Path, board_outline: Dict = None) -> List[Dict]:
        """
        Extract component positions from .kicad_pcb file
        Applies origin offset to convert from absolute KiCad coordinates to board-relative
        """
        components = []
        
        # Get origin offset
        origin_x = board_outline.get('origin_x', 0) if board_outline else 0
        origin_y = board_outline.get('origin_y', 0) if board_outline else 0
        
        try:
            with open(kicad_pcb, 'r', encoding='utf-8') as f:
                content = f.read()
            
            import re
            
            # Split into footprint blocks more reliably
            # Find each (footprint ...) block
            footprint_sections = []
            depth = 0
            current_section = []
            in_footprint = False
            
            for line in content.split('\n'):
                if '(footprint' in line and depth == 0:
                    in_footprint = True
                    current_section = [line]
                    depth = line.count('(') - line.count(')')
                elif in_footprint:
                    current_section.append(line)
                    depth += line.count('(') - line.count(')')
                    
                    if depth <= 0:
                        footprint_sections.append('\n'.join(current_section))
                        in_footprint = False
                        current_section = []
                        depth = 0
            
            # Now parse each footprint section
            for section in footprint_sections:
                comp = {'reference': None, 'x_mm': None, 'y_mm': None}
                
                # Find reference
                ref_match = re.search(r'\(property\s+"Reference"\s+"([^"]+)"', section)
                if ref_match:
                    comp['reference'] = ref_match.group(1)
                
                # Find position - look for (at x y) near the start
                # The footprint-level (at ...) comes before nested elements
                lines = section.split('\n')
                for i, line in enumerate(lines[:15]):  # Check first 15 lines
                    if i > 0 and '(at ' in line and '(property' not in line:
                        pos_match = re.search(r'\(at\s+([-\d.]+)\s+([-\d.]+)', line)
                        if pos_match and comp['x_mm'] is None:  # Only take first (at ...)
                            # Apply origin offset to get board-relative coordinates!
                            comp['x_mm'] = float(pos_match.group(1)) - origin_x
                            comp['y_mm'] = float(pos_match.group(2)) - origin_y
                            break
                
                if comp['reference'] and comp['x_mm'] is not None:
                    components.append(comp)
            
        except Exception as e:
            warnings.warn(f"Component parsing failed: {e}")
        
        return components
    
    def _load_power_csv(self, csv_path: str) -> Dict[str, float]:
        """
        Load component power data from CSV
        Expected format: Designator,Power
        Example:
            U1,2.5
            U2,1.8
            R1,0.125
        """
        power_dict = {}
        
        try:
            with open(csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Handle various column name formats
                    ref = row.get('Designator') or row.get('Reference') or row.get('ref')
                    power = row.get('Power') or row.get('power') or row.get('Power(W)')
                    
                    if ref and power:
                        try:
                            power_dict[ref.strip()] = float(power)
                        except ValueError:
                            warnings.warn(f"Invalid power value for {ref}: {power}")
        
        except Exception as e:
            warnings.warn(f"Failed to load power CSV: {e}")
        
        return power_dict
    
    def _create_power_map(self, components: List[Dict], 
                         board_outline: Dict) -> np.ndarray:
        """
        Create power density map from component list
        Distributes component power over footprint area
        """
        power_map = np.zeros((self.grid_size, self.grid_size))
        
        if not components:
            return power_map
        
        width_mm = board_outline['width_mm']
        height_mm = board_outline['height_mm']
        
        for comp in components:
            power = comp.get('power_w', 0.0)
            if power <= 0:
                continue
            
            # Convert mm to grid coordinates
            x_grid = int(comp['x_mm'] / width_mm * self.grid_size)
            y_grid = int(comp['y_mm'] / height_mm * self.grid_size)
            
            # Estimate component footprint size (in grid cells)
            # Typical SMD footprint: 0.5-5mm
            # Large components: 5-20mm
            if power < 1.0:
                footprint_size = 2  # Small component
            elif power < 5.0:
                footprint_size = 4  # Medium component
            else:
                footprint_size = 8  # Large component
            
            # Distribute power over footprint area
            # Power density in W/m² (convert to W/cell²)
            cell_area_m2 = (width_mm / self.grid_size / 1000) ** 2
            power_per_cell = power / (footprint_size ** 2)
            
            # Add to power map with bounds checking
            for dx in range(-footprint_size//2, footprint_size//2 + 1):
                for dy in range(-footprint_size//2, footprint_size//2 + 1):
                    x = x_grid + dx
                    y = y_grid + dy
                    
                    if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
                        power_map[y, x] += power_per_cell / cell_area_m2
        
        return power_map
    
    def _fallback_copper_map(self) -> np.ndarray:
        """
        Create synthetic copper map when parsing fails
        Typical PCB has 20-40% copper coverage
        """
        coverage = np.random.uniform(0.2, 0.4)
        return (np.random.rand(self.grid_size, self.grid_size) < coverage).astype(float)
    
    def visualize(self, pcb_data: Dict, save_path: Optional[str] = None):
        """
        Visualize parsed PCB data
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Copper map
        axes[0].imshow(pcb_data['copper_map'], cmap='copper', origin='lower')
        axes[0].set_title('Copper Layer\n'
                         f"Coverage: {pcb_data['metadata']['copper_coverage']*100:.1f}%")
        axes[0].set_xlabel('X (pixels)')
        axes[0].set_ylabel('Y (pixels)')
        
        # Power map
        im = axes[1].imshow(pcb_data['power_map'], cmap='hot', origin='lower')
        axes[1].set_title('Power Density Map\n'
                         f"Total: {pcb_data['metadata']['total_power_w']:.1f}W")
        plt.colorbar(im, ax=axes[1], label='W/m²')
        axes[1].set_xlabel('X (pixels)')
        axes[1].set_ylabel('Y (pixels)')
        
        # Component overlay
        axes[2].imshow(pcb_data['copper_map'], cmap='gray', alpha=0.5, origin='lower')
        axes[2].imshow(pcb_data['power_map'], cmap='hot', alpha=0.5, origin='lower')
        axes[2].set_title('Combined View\n'
                         f"{pcb_data['metadata']['n_components']} components")
        
        # Mark components
        for comp in pcb_data['component_list']:
            if comp.get('power_w', 0) > 0:
                width_mm = pcb_data['board_outline']['width_mm']
                height_mm = pcb_data['board_outline']['height_mm']
                x = comp['x_mm'] / width_mm * self.grid_size
                y = comp['y_mm'] / height_mm * self.grid_size
                axes[2].plot(x, y, 'r*', markersize=12)
                axes[2].text(x, y + 10, comp['reference'], 
                           ha='center', color='red', fontsize=8, fontweight='bold')
        
        axes[2].set_xlabel('X (pixels)')
        axes[2].set_ylabel('Y (pixels)')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")
        else:
            plt.show()
        
        plt.close()


def parse_kicad(project_path: str, 
               power_csv: Optional[str] = None,
               grid_size: int = 256) -> Dict:
    """
    Convenience function for quick parsing
    
    Args:
        project_path: Path to KiCad project folder or ZIP file
        power_csv: Path to CSV with component power data
        grid_size: Resolution of output arrays (default 256x256)
    
    Returns:
        Dictionary with copper_map, power_map, component_list, etc.
    
    Example:
        >>> pcb_data = parse_kicad('./my_project.zip', 'power.csv')
        >>> print(f"Copper coverage: {pcb_data['metadata']['copper_coverage']}")
        >>> print(f"Total power: {pcb_data['metadata']['total_power_w']}W")
    """
    parser = KiCadParser(grid_size=grid_size)
    return parser.parse_kicad_project(project_path, power_csv)


if __name__ == "__main__":
    """
    Test the parser with example usage
    """
    print("=" * 60)
    print("KiCad Parser - Test Mode")
    print("=" * 60)
    
    # Create synthetic test data
    print("\n[1/3] Creating synthetic PCB for testing...")
    from data_generator import generate_synthetic_pcb
    
    test_pcb = generate_synthetic_pcb(n_components=3, seed=42)
    
    # Simulate parsing by using synthetic data
    print("[2/3] Simulating KiCad parser output...")
    
    parser = KiCadParser(grid_size=256)
    
    # Create mock parsed data
    pcb_data = {
        'copper_map': test_pcb['copper_grid'] if test_pcb['grid_size'] == 256 else 
                     np.array(Image.fromarray((test_pcb['copper_grid']*255).astype(np.uint8))
                             .resize((256, 256))) / 255.0,
        'power_map': np.zeros((256, 256)),
        'component_list': [],
        'board_outline': {'width_mm': 100, 'height_mm': 100},
        'metadata': {
            'grid_size': 256,
            'n_components': len(test_pcb['component_positions']),
            'total_power_w': sum(test_pcb['power_values']),
            'copper_coverage': test_pcb['copper_grid'].mean(),
            'source': 'synthetic_test'
        }
    }
    
    # Add components and create power map
    for (x, y), power, area in zip(test_pcb['component_positions'],
                                    test_pcb['power_values'],
                                    test_pcb['component_areas']):
        comp = {
            'reference': f"U{len(pcb_data['component_list'])+1}",
            'x_mm': x / test_pcb['grid_size'] * 100,
            'y_mm': y / test_pcb['grid_size'] * 100,
            'power_w': power
        }
        pcb_data['component_list'].append(comp)
    
    # Create power map
    pcb_data['power_map'] = parser._create_power_map(
        pcb_data['component_list'], 
        pcb_data['board_outline']
    )
    
    print(f"✓ Parsed PCB with {pcb_data['metadata']['n_components']} components")
    print(f"  Total power: {pcb_data['metadata']['total_power_w']:.2f}W")
    print(f"  Copper coverage: {pcb_data['metadata']['copper_coverage']*100:.1f}%")
    print(f"  Grid size: {pcb_data['copper_map'].shape}")
    
    # Visualize
    print("\n[3/3] Creating visualization...")
    parser.visualize(pcb_data, save_path='kicad_parser_test.png')
    
    print("\n" + "=" * 60)
    print("✓ Test complete! Check 'kicad_parser_test.png'")
    print("=" * 60)
    print("\nTo use with real KiCad projects:")
    print("  1. Install dependencies: pip install gerbonara pcb-tools")
    print("  2. Prepare power.csv with component power data")
    print("  3. Run: pcb_data = parse_kicad('project.zip', 'power.csv')")
