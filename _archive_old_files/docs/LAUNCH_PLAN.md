# 3.5 Week MVP Plan: $100 Budget

## Budget Breakdown
- **Week 1-2:** $0 (local development)
- **Week 3:** $30 (AWS spot instances for FEM simulations)
- **Week 3.5:** $50 (deployment + domain)
- **Marketing:** $20 (Twitter ads / Product Hunt)
- **Total:** $100

---

## Week 1: Multi-Component + Better UI ✅ (DONE!)

**Completed:**
- ✅ 3-component support (2.03°C MAE)
- ✅ Validated on new test data

**This Week (Remaining 3 days):**

### Day 4-5: Upgrade Streamlit App
```python
# app.py - Add multi-component interface
st.header("PCB Thermal Predictor - Multi-Component")

num_components = st.slider("Number of Components", 1, 3, 3)

components = []
for i in range(num_components):
    with st.expander(f"Component {i+1}"):
        col1, col2, col3 = st.columns(3)
        x = col1.slider(f"X{i+1} (cm)", 0.0, 10.0, 3.0+i*2, key=f"x{i}")
        y = col2.slider(f"Y{i+1} (cm)", 0.0, 10.0, 3.0+i*2, key=f"y{i}")
        p = col3.slider(f"Power{i+1} (W)", 0.0, 5.0, 1.5, key=f"p{i}")
        components.append((x, y, p))

# Generate prediction for entire board grid
heatmap = predict_heatmap(components)
st.pyplot(heatmap_plot)
```

**Time:** 4 hours
**Cost:** $0

### Day 6-7: Add Export Features
- Export heatmap as PNG
- Export hotspot report as PDF
- Add "Share" button → generates shareable link

**Time:** 4 hours
**Cost:** $0

---

## Week 2: Real Physics Data

### Day 8-10: FEM Data Generation
**Goal:** Replace analytical model with 500 real FEM simulations

**Approach:** Use **py-pde** (free, Python-based)
```python
# generate_fem_data.py
from pde import CartesianGrid, ScalarField, DiffusionPDE
import numpy as np

def run_fem_simulation(components, board_size=10):
    grid = CartesianGrid([[0, board_size], [0, board_size]], 100)
    
    # Add heat sources
    sources = np.zeros((100, 100))
    for x, y, power in components:
        idx_x = int(x * 10)
        idx_y = int(y * 10)
        sources[idx_y, idx_x] = power * 100  # Heat flux
    
    # Solve 2D heat equation
    state = ScalarField(grid, sources)
    eq = DiffusionPDE(diffusivity=0.1)  # Thermal diffusivity of FR4
    result = eq.solve(state, t_range=10, dt=0.01)
    
    return result.data  # 100x100 temperature grid

# Generate 500 random PCB scenarios
for i in range(500):
    num_comp = np.random.randint(1, 4)
    components = [(np.random.rand()*10, np.random.rand()*10, np.random.rand()*5) 
                  for _ in range(num_comp)]
    temp_grid = run_fem_simulation(components)
    np.savez(f'data/fem_{i:04d}.npz', components=components, temps=temp_grid)
```

**Time:** 8 hours (2h coding + 6h generating overnight)
**Cost:** $0 (runs locally, ~6 hours on your CPU)

### Day 11-14: Retrain on FEM Data
```python
# Load FEM data instead of analytical
data_files = glob('data/fem_*.npz')
X_train = []
Y_train = []

for f in data_files:
    sim = np.load(f)
    components = sim['components']
    temps = sim['temps']
    
    # Sample 10 random query points per simulation
    for _ in range(10):
        x, y = np.random.rand(2) * 10
        idx_x, idx_y = int(x*10), int(y*10)
        true_temp = temps[idx_y, idx_x]
        
        input_vec = [x, y] + [item for comp in components for item in comp]
        # Pad to 11 inputs if fewer than 3 components
        while len(input_vec) < 11:
            input_vec.extend([0, 0, 0])
        
        X_train.append(input_vec)
        Y_train.append(true_temp)

# Train on 5,000 FEM samples (500 sims × 10 points)
```

**Expected MAE:** 3-5°C (slightly worse due to real physics complexity, but more accurate!)

**Time:** 6 hours
**Cost:** $0

---

## Week 3: Scale & Polish

### Day 15-17: Generate 10K FEM Simulations (Cloud)
**Problem:** 10,000 simulations = 60+ hours on your laptop

**Solution:** Use AWS EC2 **Spot Instances** (75% discount)
- **Instance:** c6i.4xlarge (16 vCPUs) - $0.10/hour spot price
- **Time:** 4 hours (16x parallel speedup)
- **Cost:** $0.40 + data transfer = **$1**

**Better option:** Use **Google Colab Pro** ($10/month)
- Free GPU (not needed here, just CPU parallelism)
- Run `generate_fem_data.py` in notebook
- Download all .npz files
- **Cost:** $10

**Cheapest option:** Keep 500 simulations, use data augmentation
- Rotate boards: 0°, 90°, 180°, 270° → 2,000 samples
- Mirror: left-right flip → 4,000 samples
- **Cost:** $0

**Recommendation:** Use data augmentation (free)

**Time:** 2 hours setup
**Cost:** $0

### Day 18-19: Model Optimization
- Convert to ONNX for 2-3x speedup
- Quantize to INT8 (50% size reduction)
- Add model caching

```python
# Export to ONNX
import torch.onnx
dummy_input = torch.randn(1, 11)
torch.onnx.export(model, dummy_input, "heat_model.onnx")

# Use ONNX Runtime in app.py
import onnxruntime as ort
session = ort.InferenceSession("heat_model.onnx")
prediction = session.run(None, {"input": input_data})
```

**Time:** 3 hours
**Cost:** $0

### Day 20-21: Professional UI
**Current:** Streamlit (clunky sliders)
**Upgrade:** Add drag-and-drop component placement

```python
# Use streamlit-drawable-canvas
from streamlit_drawable_canvas import st_canvas

canvas = st_canvas(
    stroke_width=0,
    stroke_color="#000",
    background_image=pcb_background,
    height=500,
    width=500,
    drawing_mode="point",
    key="canvas",
)

# User clicks on PCB → add component there
if canvas.json_data:
    components = parse_canvas_clicks(canvas.json_data)
    heatmap = predict(components)
```

**Time:** 6 hours
**Cost:** $0

---

## Week 3.5: Launch

### Day 22-23: Deployment
**Host on:** **Fly.io** (free tier: 3 shared CPUs, 256MB RAM)

```bash
# Create Dockerfile
FROM python:3.11-slim
COPY . /app
WORKDIR /app
RUN pip install -r requirements.txt
CMD streamlit run app.py --server.port 8080

# Deploy
fly launch
fly deploy
```

**Alternative:** **Streamlit Cloud** (free, but limited to 1GB RAM)

**Time:** 2 hours
**Cost:** $0 (free tier) or $5/month (Fly.io hobby plan)

### Day 24: Landing Page + Launch
**Landing page:** Use **Carrd.co** (free) or **GitHub Pages**

**Content:**
- Hero: "Predict PCB hotspots in 30 seconds"
- Demo video (screen recording)
- "Try it free" button → deployed Streamlit app
- Email capture for beta users

**Launch on:**
- Hacker News (Show HN)
- Reddit: r/PrintedCircuitBoard, r/Electronics
- Twitter: Tag @kicad_pcb, @adafruit
- Product Hunt (optional, can wait)

**Time:** 4 hours
**Cost:** $0

### Day 25: Analytics + Monitoring
- Add Google Analytics to landing page
- Track: visitors, app launches, predictions made
- Set up **Sentry** for error tracking (free tier)

**Time:** 2 hours
**Cost:** $0

---

## Validation Checklist (Before Launch)

- [ ] Test with 1, 2, and 3 components → MAE <5°C
- [ ] Stress test: 100 predictions in 10 seconds
- [ ] Mobile responsive (test on phone)
- [ ] Error handling: invalid inputs, network issues
- [ ] Privacy: no user data stored
- [ ] License: MIT or Apache 2.0

---

## Post-Launch Roadmap (Week 4+)

### If you get 100+ users:
1. **Week 4:** Gerber file import (use `gerber-tools`)
2. **Week 5:** 4-layer PCB support
3. **Week 6:** Thermal vias optimization suggestions

### If you get 1,000+ users:
1. **Freemium model:**
   - Free: 3 components, 2-layer
   - Pro ($9/mo): 20 components, 4-layer, Gerber import
2. **API access:** $0.01/prediction for B2B

### If you get 10,000+ users:
1. **Raise funding:** $100K seed to build full FEM dataset
2. **Hire:** 1 ML engineer + 1 EE
3. **Build:** KiCad/Altium plugins
4. **Target:** Manufacturing companies ($1K-10K/year contracts)

---

## Budget Summary

| Item | Cost | Notes |
|------|------|-------|
| Development (Weeks 1-3) | $0 | Local machine |
| Cloud compute (optional) | $10 | Colab Pro for 10K sims |
| Domain name | $12 | pcb-thermal.ai on Namecheap |
| Deployment | $0 | Fly.io free tier |
| Marketing | $20 | Twitter ads |
| Buffer | $58 | For unexpected costs |
| **TOTAL** | **$100** | |

---

## Success Metrics

**Week 1:** ✅ Multi-component working
**Week 2:** 500 FEM simulations generated
**Week 3:** Deployed app with <2 sec predictions
**Week 3.5:** 50+ users trying the demo

**6-month goal:** 1,000 users, 10 paying customers ($9/mo) = $90/mo revenue

---

## Risk Mitigation

**Risk 1:** FEM simulations too slow
- **Backup:** Use analytical model + noise injection to simulate imperfections

**Risk 2:** Model accuracy drops with real data
- **Backup:** Hybrid model (analytical + learned correction term)

**Risk 3:** No user traction
- **Backup:** Pivot to "thermal analysis as a service" API for manufacturing

---

## Next Steps (RIGHT NOW)

Run this to prepare Week 2:
```bash
pip install py-pde tqdm
mkdir data
```

Then start `generate_fem_data.py` tomorrow morning and let it run overnight.

You're **Day 1 ahead of schedule** because you just completed Week 1 Milestone 1! 🚀
