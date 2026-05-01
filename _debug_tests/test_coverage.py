from kicad_parser import KiCadParser

parser = KiCadParser(256)
data = parser.parse_kicad_project(
    'test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer',
    'test_real_pcb/pic_programmer/kicad-master-demos-pic_programmer/demos/pic_programmer/power.csv'
)

print(f"Copper coverage: {data['metadata']['copper_coverage']*100:.1f}%")
print(f"Total power: {data['metadata']['total_power_w']:.2f}W")
print(f"Components: {data['metadata']['n_components']}")

parser.visualize(data, save_path='test_coverage_result.png')
print("Saved to: test_coverage_result.png")
