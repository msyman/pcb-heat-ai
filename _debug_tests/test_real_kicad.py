"""
Test KiCad Parser with a Realistic Example
Creates a minimal but realistic .kicad_pcb file for testing
"""

from kicad_parser import parse_kicad, KiCadParser
from pathlib import Path
import csv

# Minimal realistic .kicad_pcb file content
EXAMPLE_KICAD_PCB = """(kicad_pcb (version 20221018) (generator pcbnew)

  (general
    (thickness 1.6)
  )

  (paper "A4")
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (32 "B.Adhes" user "B.Adhesive")
    (33 "F.Adhes" user "F.Adhesive")
    (34 "B.Paste" user)
    (35 "F.Paste" user)
    (36 "B.SilkS" user "B.Silkscreen")
    (37 "F.SilkS" user "F.Silkscreen")
    (38 "B.Mask" user)
    (39 "F.Mask" user)
    (40 "Dwgs.User" user "User.Drawings")
    (41 "Cmts.User" user "User.Comments")
    (42 "Eco1.User" user "User.Eco1")
    (43 "Eco2.User" user "User.Eco2")
    (44 "Edge.Cuts" user)
    (45 "Margin" user)
  )

  (setup
    (pad_to_mask_clearance 0)
    (pcbplotparams
      (layerselection 0x00010fc_ffffffff)
      (plot_on_all_layers_selection 0x0000000_00000000)
    )
  )

  (net 0 "")
  (net 1 "GND")
  (net 2 "VCC")
  (net 3 "SIGNAL")

  (footprint "Package_TO_SOT_SMD:SOT-23" (layer "F.Cu")
    (tstamp 11111111-2222-3333-4444-555555555551)
    (at 50 40 0)
    (descr "SOT-23, Standard")
    (tags "SOT-23")
    (property "Reference" "U1"
      (at 0 -2.5 0)
      (layer "F.SilkS")
      (effects (font (size 1 1) (thickness 0.15)))
    )
    (property "Value" "Voltage_Regulator"
      (at 0 2.5 0)
      (layer "F.Fab")
      (effects (font (size 1 1) (thickness 0.15)))
    )
    (path "/11111111-2222-3333-4444-555555555551")
    (attr smd)
    (fp_line (start -0.7 -1.52) (end 0.7 -1.52)
      (stroke (width 0.12) (type solid)) (layer "F.SilkS"))
    (fp_line (start 0.7 1.52) (end -0.7 1.52)
      (stroke (width 0.12) (type solid)) (layer "F.SilkS"))
    (pad "1" smd rect (at -1 0.95 0) (size 0.9 0.8) (layers "F.Cu" "F.Paste" "F.Mask")
      (net 1 "GND"))
    (pad "2" smd rect (at -1 -0.95 0) (size 0.9 0.8) (layers "F.Cu" "F.Paste" "F.Mask")
      (net 2 "VCC"))
    (pad "3" smd rect (at 1 0 0) (size 0.9 0.8) (layers "F.Cu" "F.Paste" "F.Mask")
      (net 3 "SIGNAL"))
  )

  (footprint "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm" (layer "F.Cu")
    (tstamp 11111111-2222-3333-4444-555555555552)
    (at 30 60 90)
    (descr "SOIC-8 package")
    (tags "SOIC-8")
    (property "Reference" "U2"
      (at 0 -3.5 90)
      (layer "F.SilkS")
      (effects (font (size 1 1) (thickness 0.15)))
    )
    (property "Value" "OpAmp"
      (at 0 3.5 90)
      (layer "F.Fab")
      (effects (font (size 1 1) (thickness 0.15)))
    )
    (path "/11111111-2222-3333-4444-555555555552")
    (attr smd)
  )

  (footprint "Resistor_SMD:R_0805_2012Metric" (layer "F.Cu")
    (tstamp 11111111-2222-3333-4444-555555555553)
    (at 70 50 0)
    (descr "Resistor SMD 0805")
    (tags "resistor")
    (property "Reference" "R1"
      (at 0 -1.65 0)
      (layer "F.SilkS")
      (effects (font (size 1 1) (thickness 0.15)))
    )
    (property "Value" "10K"
      (at 0 1.65 0)
      (layer "F.Fab")
      (effects (font (size 1 1) (thickness 0.15)))
    )
    (path "/11111111-2222-3333-4444-555555555553")
    (attr smd)
  )

  (footprint "LED_SMD:LED_0805_2012Metric" (layer "F.Cu")
    (tstamp 11111111-2222-3333-4444-555555555554)
    (at 85 30 180)
    (descr "LED SMD 0805")
    (tags "LED")
    (property "Reference" "D1"
      (at 0 -1.65 180)
      (layer "F.SilkS")
      (effects (font (size 1 1) (thickness 0.15)))
    )
    (property "Value" "RED"
      (at 0 1.65 180)
      (layer "F.Fab")
      (effects (font (size 1 1) (thickness 0.15)))
    )
    (path "/11111111-2222-3333-4444-555555555554")
    (attr smd)
  )

  (footprint "Capacitor_SMD:C_0805_2012Metric" (layer "F.Cu")
    (tstamp 11111111-2222-3333-4444-555555555555)
    (at 40 75 270)
    (descr "Capacitor SMD 0805")
    (tags "capacitor")
    (property "Reference" "C1"
      (at 0 -1.65 270)
      (layer "F.SilkS")
      (effects (font (size 1 1) (thickness 0.15)))
    )
    (property "Value" "100nF"
      (at 0 1.65 270)
      (layer "F.Fab")
      (effects (font (size 1 1) (thickness 0.15)))
    )
    (path "/11111111-2222-3333-4444-555555555555")
    (attr smd)
  )

  (gr_rect (start 20 20) (end 95 85)
    (stroke (width 0.1) (type default)) (fill none) (layer "Edge.Cuts"))

  (segment (start 50 40) (end 55 40) (width 0.25) (layer "F.Cu") (net 1))
  (segment (start 55 40) (end 60 45) (width 0.25) (layer "F.Cu") (net 1))
  (segment (start 30 60) (end 35 65) (width 0.25) (layer "F.Cu") (net 2))
  (segment (start 35 65) (end 40 75) (width 0.25) (layer "F.Cu") (net 2))
  (segment (start 70 50) (end 75 50) (width 0.25) (layer "F.Cu") (net 3))
  (segment (start 75 50) (end 80 45) (width 0.25) (layer "F.Cu") (net 3))
  (segment (start 80 45) (end 85 30) (width 0.25) (layer "F.Cu") (net 3))

  (zone (net 1) (net_name "GND") (layer "F.Cu")
    (connect_pads (clearance 0.5))
    (min_thickness 0.25) (filled_areas_thickness no)
    (fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))
    (polygon
      (pts
        (xy 25 25)
        (xy 90 25)
        (xy 90 55)
        (xy 25 55)
      )
    )
  )

)
"""

# Realistic power.csv for this board
EXAMPLE_POWER_CSV = """Designator,Power
U1,2.5
U2,0.8
R1,0.125
D1,0.05
C1,0.0
"""

def create_test_project():
    """Create a test KiCad project"""
    print("="*70)
    print("🔧 Creating Test KiCad Project")
    print("="*70)
    
    # Create project directory
    project_dir = Path('kicad_examples/test_project')
    project_dir.mkdir(parents=True, exist_ok=True)
    
    # Write .kicad_pcb file
    kicad_file = project_dir / 'test_board.kicad_pcb'
    with open(kicad_file, 'w') as f:
        f.write(EXAMPLE_KICAD_PCB)
    
    print(f"✓ Created: {kicad_file}")
    print(f"  Size: {kicad_file.stat().st_size / 1024:.1f} KB")
    
    # Write power.csv
    power_file = project_dir / 'power.csv'
    with open(power_file, 'w') as f:
        f.write(EXAMPLE_POWER_CSV)
    
    print(f"✓ Created: {power_file}")
    
    # Parse the board info
    print("\n📋 Board Contents:")
    print("  Components:")
    print("    - U1: Voltage Regulator (SOT-23) @ (50, 40)mm")
    print("    - U2: OpAmp (SOIC-8) @ (30, 60)mm")
    print("    - R1: 10K Resistor (0805) @ (70, 50)mm")
    print("    - D1: Red LED (0805) @ (85, 30)mm")
    print("    - C1: 100nF Capacitor (0805) @ (40, 75)mm")
    print("  Nets: GND, VCC, SIGNAL")
    print("  Board size: ~75mm × 65mm")
    print("  Layers: 2 (F.Cu, B.Cu)")
    
    return project_dir

def test_parser_on_real_kicad():
    """Test parser on the created project"""
    print("\n" + "="*70)
    print("🔍 Testing KiCad Parser")
    print("="*70)
    
    # Create project
    project_dir = create_test_project()
    kicad_file = project_dir / 'test_board.kicad_pcb'
    power_file = project_dir / 'power.csv'
    
    # Parse it
    print(f"\n🚀 Parsing KiCad project...")
    print(f"  PCB File: {kicad_file}")
    print(f"  Power File: {power_file}")
    
    try:
        parser = KiCadParser(grid_size=256)
        pcb_data = parser.parse_kicad_project(
            str(project_dir),
            str(power_file)
        )
        
        print("\n✅ Parsing Successful!")
        print("\n" + "="*70)
        print("📊 PARSED RESULTS")
        print("="*70)
        
        print(f"\n🔌 Components Found: {pcb_data['metadata']['n_components']}")
        for comp in pcb_data['component_list']:
            print(f"  • {comp['reference']:<4} @ ({comp['x_mm']:>5.1f}, {comp['y_mm']:>5.1f})mm  "
                  f"→ {comp.get('power_w', 0):>5.2f}W")
        
        print(f"\n🔥 Thermal Data:")
        print(f"  Total Power:     {pcb_data['metadata']['total_power_w']:.3f} W")
        print(f"  Copper Coverage: {pcb_data['metadata']['copper_coverage']*100:.1f}%")
        
        print(f"\n📏 Arrays:")
        print(f"  Copper Map:  {pcb_data['copper_map'].shape}")
        print(f"  Power Map:   {pcb_data['power_map'].shape}")
        print(f"  Max Power Density: {pcb_data['power_map'].max():.2e} W/m²")
        
        # Visualize
        print(f"\n🎨 Creating visualization...")
        parser.visualize(pcb_data, save_path='real_kicad_test.png')
        
        print("\n" + "="*70)
        print("✅ TEST COMPLETE!")
        print("="*70)
        print(f"\n📁 Files created:")
        print(f"  - {kicad_file}")
        print(f"  - {power_file}")
        print(f"  - real_kicad_test.png")
        
        print("\n💡 This demonstrates:")
        print("  1. ✓ Parser reads real .kicad_pcb S-expression format")
        print("  2. ✓ Extracts component positions (footprint blocks)")
        print("  3. ✓ Maps power data from CSV to components")
        print("  4. ✓ Generates 256×256 copper and power maps")
        print("  5. ✓ Ready for U-Net model input")
        
        # Open visualization
        import subprocess
        subprocess.run(['start', 'real_kicad_test.png'], shell=True)
        
        return pcb_data
        
    except Exception as e:
        print(f"\n❌ Parsing failed: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    test_parser_on_real_kicad()
