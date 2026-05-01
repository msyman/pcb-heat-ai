# 🔍 KiCad Parser Explained

## How It Works

The `kicad_parser.py` uses a **multi-level fallback strategy** to parse PCB files:

```
┌─────────────────────────────────────────────────────────────┐
│  INPUT: KiCad Project                                       │
│  - my_project.zip OR                                        │
│  - folder/ containing:                                      │
│    ├── project.kicad_pcb    (KiCad design file)           │
│    ├── gerbers/             (manufacturing files)          │
│    └── power.csv            (component power data)         │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│  STEP 1: Find Files                                         │
│  - Extract .zip if needed                                   │
│  - Search for .kicad_pcb file                              │
│  - Search for Gerber directory (gerbers/, fabrication/)    │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│  STEP 2: Parse Copper Layers (3 methods, tries in order)   │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ METHOD 1: Gerber Files (BEST) ✨                    │  │
│  │ Uses: gerbonara library                              │  │
│  │ Files: *.gtl (top copper), *.gbl (bottom copper)    │  │
│  │ Pros: Industry standard, most accurate               │  │
│  │ Requires: pip install gerbonara                      │  │
│  └─────────────────────────────────────────────────────┘  │
│           ↓ (if gerbonara not available)                   │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ METHOD 2: .kicad_pcb Parser (FALLBACK)              │  │
│  │ Parses: KiCad S-expression format directly          │  │
│  │ Extracts: (segment), (via), (zone) copper areas     │  │
│  │ Pros: No external dependencies                       │  │
│  │ Cons: Less accurate, simplified                      │  │
│  └─────────────────────────────────────────────────────┘  │
│           ↓ (if no PCB files found)                        │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ METHOD 3: Synthetic (DEMO MODE)                     │  │
│  │ Generates: Typical PCB pattern (~30% copper)        │  │
│  │ Use case: Testing without real PCB files            │  │
│  └─────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│  STEP 3: Parse Component Positions                         │
│  From .kicad_pcb file:                                     │
│  - Find (footprint ...) blocks                             │
│  - Extract reference designator: "U1", "R5", etc.         │
│  - Extract position: (at 50.8 38.1) in millimeters        │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│  STEP 4: Load Power Data                                   │
│  From power.csv:                                           │
│  ┌───────────────────────┐                                 │
│  │ Designator, Power     │                                 │
│  │ U1, 2.5               │  Maps component → power (W)    │
│  │ U2, 1.8               │                                 │
│  │ R1, 0.125             │                                 │
│  └───────────────────────┘                                 │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│  STEP 5: Rasterize to 256×256 Grids                       │
│                                                             │
│  ┌──────────────────────┐   ┌──────────────────────┐      │
│  │   COPPER MAP         │   │    POWER MAP          │      │
│  │  [256, 256]          │   │   [256, 256]          │      │
│  │                      │   │                       │      │
│  │  1 = copper trace    │   │  Heat density (W/m²)  │      │
│  │  0 = FR4 substrate   │   │  at each pixel        │      │
│  │                      │   │                       │      │
│  │  █░░░░░░█░░░         │   │  ▒▒░░░░░░░░░░        │      │
│  │  ███░░░░██░░         │   │  ███░░░░░░░░░        │      │
│  │  ░░░░░░░░░░█         │   │  ░░░░░░▒▒▒░░░        │      │
│  │  ░█████░░░░░         │   │  ░░░░░░░░░░░░        │      │
│  └──────────────────────┘   └──────────────────────┘      │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│  OUTPUT: Structured Data Ready for AI Model                │
│  {                                                          │
│    'copper_map': np.array [256, 256],                      │
│    'power_map': np.array [256, 256],                       │
│    'component_list': [{ref: 'U1', power: 2.5, x: 34}, ...],│
│    'board_outline': {width_mm: 100, height_mm: 100},       │
│    'metadata': {n_components: 5, total_power_w: 12.3}      │
│  }                                                          │
└─────────────────────────────────────────────────────────────┘
```

## Current Status

**Right now**, the parser uses **METHOD 2 (fallback)** because the optional libraries aren't installed yet.

### To Enable Full Gerber Parsing:

```powershell
pip install gerbonara pcb-tools
```

This will enable **METHOD 1** for the most accurate copper layer extraction.

---

## Example Usage

```python
from kicad_parser import parse_kicad

# Parse a KiCad project
pcb_data = parse_kicad(
    project_path='my_board.zip',  # or folder path
    power_csv='power.csv'
)

# Access parsed data
print(f"Components found: {pcb_data['metadata']['n_components']}")
print(f"Total power: {pcb_data['metadata']['total_power_w']}W")
print(f"Copper coverage: {pcb_data['metadata']['copper_coverage']*100:.1f}%")

# Use in AI model
import torch
from models.unet_v2 import RunawayNetV2Lite

model = RunawayNetV2Lite()
model.load_state_dict(torch.load('heat_model_v2.pth'))

input_tensor = torch.stack([
    torch.tensor(pcb_data['copper_map']),
    torch.tensor(pcb_data['power_map'])
]).unsqueeze(0)

temperature = model(input_tensor).squeeze().detach().numpy()
print(f"Max temperature: {temperature.max():.1f}°C")
```

---

## What Makes It Robust

1. **Graceful Degradation**: Works even without external libraries
2. **Multiple Input Formats**: Accepts .zip, folders, direct files
3. **Fallback Modes**: Demo mode works without any PCB files
4. **Error Handling**: Catches parsing failures, provides warnings
5. **Industry Standard**: Gerber files work with any PCB design tool

This means your demo will **always work**, even if someone uploads an unusual file format!
