# 🚀 4-Week Sprint Plan: KiCad-to-Heatmap Demo

**Goal:** Build a web-based PCB thermal analysis tool where users upload KiCad files and get instant thermal predictions with 2D heatmaps, transient analysis, and 3D visualization.

**Final Demo:** A user uploads their PCB design → sees thermal heatmap in <10 seconds → gets transient heating animation → views interactive 3D thermal distribution → sees "AI: 48ms vs FEM: 10 minutes" comparison.

---

## 📅 Week 1: KiCad Ingestion & Image-Based Model (V2)

**Objective:** Transform from synthetic feature-based data to real PCB file processing with image-based neural networks.

### Tasks

#### 1.1 Create KiCad Parser Module (`kicad_parser.py`)
**What:** Extract structured data from KiCad project files.

**Implementation:**
```python
def parse_kicad(project_path: str) -> dict:
    """
    Input: Path to KiCad project folder (containing .kicad_pcb, Gerber files, BOM)
    Output: {
        'copper_map': np.ndarray [256, 256],  # Binary: 1=copper, 0=FR4
        'power_map': np.ndarray [256, 256],    # Float: W/m² heat flux
        'component_list': List[dict],           # [{ref: 'U1', power: 2.5, x: 34, y: 128}, ...]
        'board_outline': np.ndarray,            # Polygon coordinates
        'metadata': {...}
    }
    """
```

**Steps:**
1. Install dependencies: `pip install gerber-tools pcb-tools gerbonara`
2. Parse `.kicad_pcb` file to extract:
   - Board outline (Edge.Cuts layer)
   - Copper layers (F.Cu, B.Cu)
   - Component positions and footprints
3. Rasterize copper layers to 256x256 binary image
4. Read user-provided `power.csv` (format: `Designator,Power(W)`)
5. Map component power to spatial grid using footprint size

**Validation:**
- Test on 3 sample KiCad projects (LED board, Arduino shield, Raspberry Pi HAT)
- Verify copper coverage % matches visual inspection
- Check power map hotspots align with high-power components

**Time:** 2 days

---

#### 1.2 Design U-Net Architecture (`models/unet_v2.py`)
**What:** Replace feature-based model with image-to-image CNN.

**Architecture:**
```python
class RunawayNetV2(nn.Module):
    """
    U-Net for thermal prediction
    Input: [B, 2, 256, 256] - Channels: [copper_map, power_map]
    Output: [B, 1, 256, 256] - Predicted temperature (°C)
    """
    def __init__(self):
        # Encoder (downsampling)
        self.enc1 = ConvBlock(2, 64)      # 256 → 256
        self.enc2 = ConvBlock(64, 128)    # 128 → 128
        self.enc3 = ConvBlock(128, 256)   # 64 → 64
        self.enc4 = ConvBlock(256, 512)   # 32 → 32
        
        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024)  # 16 → 16
        
        # Decoder (upsampling with skip connections)
        self.dec4 = UpConvBlock(1024, 512)
        self.dec3 = UpConvBlock(512, 256)
        self.dec2 = UpConvBlock(256, 128)
        self.dec1 = UpConvBlock(128, 64)
        
        # Output layer
        self.out = nn.Conv2d(64, 1, kernel_size=1)
```

**Key Features:**
- Skip connections preserve spatial details
- Batch normalization for training stability
- ~25M parameters (reasonable for Colab)

**Time:** 1 day

---

#### 1.3 Update Data Generator (`data_generator_v2.py`)
**What:** Generate image-based training data instead of feature vectors.

**Changes:**
```python
def generate_image_training_sample():
    """
    Old format: [x, y, power, cx, cy, ...] → temp (scalar)
    New format: (copper_map, power_map) → temperature_map (all 256x256 images)
    """
    # 1. Generate synthetic PCB
    pcb = generate_synthetic_pcb(n_components=random.randint(1, 5))
    
    # 2. Create input images
    copper_map = pcb['copper_grid']  # Already 256x256
    power_map = create_power_density_map(pcb['component_positions'], 
                                         pcb['power_values'],
                                         pcb['component_areas'])
    
    # 3. Run FEM simulation to get ground truth
    temp_map = simulate_heat_fem(pcb, resolution=256)
    
    return {
        'input': np.stack([copper_map, power_map]),  # [2, 256, 256]
        'target': temp_map[np.newaxis, ...]          # [1, 256, 256]
    }
```

**Dataset Size:**
- 100,000 samples
- File size: ~50GB (use checkpoint saves every 1000 samples)
- Generation time: ~10 hours on CPU (parallelize with multiprocessing)

**Checkpoint System:**
```python
# Save every 1000 samples to avoid losing progress
if i % 1000 == 0:
    save_checkpoint(dataset, f'image_dataset_v2.pkl.checkpoint_{i}')
```

**Time:** 2 days (including overnight generation)

---

#### 1.4 Train RunawayNetV2 (`train_v2.py`)
**What:** Train U-Net on Google Colab with GPU acceleration.

**Training Script:**
```python
def train_unet():
    model = RunawayNetV2().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()
    
    for epoch in range(50):
        for batch in train_loader:
            copper_power = batch['input'].cuda()  # [B, 2, 256, 256]
            target_temp = batch['target'].cuda()   # [B, 1, 256, 256]
            
            pred_temp = model(copper_power)
            loss = criterion(pred_temp, target_temp)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
```

**Hyperparameters:**
- Batch size: 8 (fits in 12GB GPU RAM)
- Learning rate: 1e-4 (with ReduceLROnPlateau scheduler)
- Epochs: 50
- Training time: ~6 hours on Colab T4 GPU

**Success Criteria:**
- Validation MAE < 5°C
- Visual inspection: predicted heatmaps look realistic
- Handles edge cases (no components, dense clusters)

**Time:** 1 day

---

### ✅ Week 1 Milestone
**Deliverable:** A Python script that:
```python
# Input: KiCad project folder
pcb_data = parse_kicad('./example_project/')

# Feed to model
model = RunawayNetV2()
model.load_state_dict(torch.load('heat_model_v2.pth'))

input_tensor = torch.tensor(np.stack([pcb_data['copper_map'], 
                                      pcb_data['power_map']]))
predicted_temp = model(input_tensor[None, ...]).squeeze()

# Output: 256x256 temperature prediction
print(f"Max temp: {predicted_temp.max()}°C")
```

---

## 📅 Week 2: Web Demo with Visual Overlay

**Objective:** Wrap backend in user-friendly Streamlit interface with PCB+heatmap visualization.

### Tasks

#### 2.1 Streamlit App Skeleton (`app_v2.py`)
**What:** Basic web interface with file uploads.

**Layout:**
```
┌─────────────────────────────────────────┐
│  🔥 PCB Heat AI - KiCad Thermal Analysis│
├─────────────────────────────────────────┤
│  📤 Upload KiCad Project (.zip)         │
│  📤 Upload Component Power (power.csv)   │
│  🔵 [Analyze PCB] Button                │
├─────────────────────────────────────────┤
│  (Results appear here after analysis)   │
└─────────────────────────────────────────┘
```

**Code:**
```python
import streamlit as st

st.title("🔥 PCB Heat AI - KiCad Thermal Analysis")

# File uploads
kicad_zip = st.file_uploader("Upload KiCad Project (.zip)", type=['zip'])
power_csv = st.file_uploader("Upload Component Power (CSV)", type=['csv'])

if st.button("Analyze PCB") and kicad_zip and power_csv:
    with st.spinner("Analyzing thermal distribution..."):
        # Processing happens here
        st.success("Analysis complete!")
```

**Time:** 0.5 days

---

#### 2.2 Integrate Pipeline (`app_v2.py`)
**What:** Connect parser → model → results.

**Flow:**
```python
# 1. Unzip uploaded file
with zipfile.ZipFile(kicad_zip) as z:
    z.extractall('./temp_project/')

# 2. Parse KiCad files
pcb_data = parse_kicad('./temp_project/', power_csv)

# 3. Run AI inference
model = load_cached_model()
temp_pred = model(create_input_tensor(pcb_data))

# 4. Display results
display_results(pcb_data, temp_pred)
```

**Time:** 1 day

---

#### 2.3 PCB + Heatmap Overlay Visualization
**What:** Beautiful composite image showing PCB layout with thermal overlay.

**Implementation:**
```python
def create_thermal_overlay(pcb_data, temp_map):
    """
    Create composite image:
    - Base layer: PCB copper traces (black and white)
    - Overlay: Temperature heatmap (jet colormap, 50% alpha)
    """
    # Render PCB base image
    pcb_img = render_pcb_layout(pcb_data['copper_map'])
    
    # Create temperature overlay
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(pcb_img, cmap='gray', alpha=1.0)
    
    # Overlay heatmap
    temp_overlay = ax.imshow(temp_map, cmap='jet', alpha=0.5, 
                             vmin=25, vmax=temp_map.max())
    
    # Add colorbar
    cbar = plt.colorbar(temp_overlay, ax=ax)
    cbar.set_label('Temperature (°C)', fontsize=14)
    
    # Mark hotspots
    hotspot_coords = find_hotspots(temp_map, threshold=80)
    ax.scatter(hotspot_coords[:, 0], hotspot_coords[:, 1], 
               c='red', s=200, marker='x', linewidths=3)
    
    return fig
```

**Time:** 1.5 days

---

#### 2.4 Thermal Metrics Dashboard
**What:** Display key statistics and stability prediction.

**Metrics Card:**
```
┌─────────────────────────────────────┐
│  🌡️ Thermal Analysis Results       │
├─────────────────────────────────────┤
│  Max Temperature:  112.4°C          │
│  Mean Temperature: 58.7°C           │
│  Min Temperature:  28.3°C           │
│  Hotspot Count:    3                │
│  Status: ⚠️ Thermal Runaway Risk    │
│  Time-to-Runaway:  42.7 seconds     │
└─────────────────────────────────────┘
```

**Code:**
```python
col1, col2, col3 = st.columns(3)
col1.metric("Max Temp", f"{temp_map.max():.1f}°C", 
            delta=f"+{temp_map.max()-85:.1f}°C" if temp_map.max() > 85 else None,
            delta_color="inverse")
col2.metric("Mean Temp", f"{temp_map.mean():.1f}°C")
col3.metric("Hotspots", count_hotspots(temp_map))

# Stability prediction
if predict_stable(temp_map):
    st.success("✅ Thermal design is stable")
else:
    st.error("⚠️ WARNING: Thermal runaway risk detected")
```

**Time:** 1 day

---

### ✅ Week 2 Milestone
**Deliverable:** Working web app where you can:
1. Upload a real KiCad project (.zip)
2. Upload power CSV
3. Click "Analyze"
4. See: PCB layout, thermal heatmap overlay, key metrics

**Demo-ability:** This is already impressive for most engineers!

---

## 📅 Week 3: Transient & 3D Analysis (Advanced Features)

**Objective:** Add time-lapse heating animation and 3D thermal visualization.

### Tasks

#### 3.1 ConvLSTM2D Transient Model (`models/convlstm.py`)
**What:** Predict temperature evolution over time.

**Architecture:**
```python
class TransientThermalNet(nn.Module):
    """
    Predict temperature evolution T(x,y,t)
    Input: [B, 2, 256, 256] - copper_map, power_map at T=0
    Output: [B, 30, 256, 256] - Temperature at T=0s, 2s, 4s, ..., 60s
    """
    def __init__(self):
        self.encoder = ConvEncoder(2, 128)
        self.lstm = ConvLSTM2d(128, 128, kernel_size=3, num_layers=3)
        self.decoder = ConvDecoder(128, 1)
    
    def forward(self, copper_power):
        # Encode initial state
        hidden = self.encoder(copper_power)
        
        # Unroll LSTM for 30 timesteps
        outputs = []
        for t in range(30):
            hidden = self.lstm(hidden)
            temp_t = self.decoder(hidden)
            outputs.append(temp_t)
        
        return torch.stack(outputs, dim=1)  # [B, 30, 256, 256]
```

**Time:** 2 days

---

#### 3.2 Generate Time-Series Training Data
**What:** Modify FEM solver to save transient states.

**Implementation:**
```python
def generate_transient_sample():
    pcb = generate_synthetic_pcb()
    
    # Run time-dependent FEM
    time_steps = 30  # 0s to 60s, 2s intervals
    dt = 2.0  # seconds
    
    temp_history = simulate_transient_heat(
        pcb, 
        time_steps=time_steps, 
        dt=dt,
        resolution=256
    )
    
    return {
        'input': np.stack([pcb['copper_grid'], pcb['power_map']]),
        'target': temp_history  # [30, 256, 256]
    }
```

**Dataset:**
- 10,000 samples (smaller than steady-state due to computational cost)
- Generation time: ~50 hours (parallelize on 8 cores → 6 hours)

**Time:** 2 days (mostly waiting for data generation)

---

#### 3.3 Train Transient Model
**What:** Train ConvLSTM on Colab.

**Training:**
- Batch size: 4 (video sequences are memory-intensive)
- Epochs: 30
- Training time: ~8 hours on Colab A100
- Loss: MSE on all 30 frames

**Success Criteria:**
- Predicted heating curve matches FEM trend
- No temporal artifacts (flickering, discontinuities)

**Time:** 1 day

---

#### 3.4 Time-Lapse Animation (`app_v2.py`)
**What:** Display transient analysis as video/slider.

**Implementation:**
```python
# Generate 30-frame prediction
transient_model = load_transient_model()
temp_sequence = transient_model(input_tensor)  # [30, 256, 256]

# Create animation
import imageio
frames = []
for i, temp_frame in enumerate(temp_sequence):
    fig = create_heatmap_frame(temp_frame, time=i*2)
    frames.append(fig_to_array(fig))

# Save as GIF
imageio.mimsave('heating_animation.gif', frames, duration=0.2)

# Display in Streamlit
st.image('heating_animation.gif')

# Add slider for manual scrubbing
time_step = st.slider("Time (seconds)", 0, 60, 0, 2)
st.image(create_heatmap_frame(temp_sequence[time_step//2]))
```

**Time:** 1 day

---

#### 3.5 3D Thermal Visualization
**What:** Interactive 3D view of heat penetrating PCB layers.

**Approach (Simplified 3D):**
```python
def create_3d_thermal_view(temp_surface):
    """
    Fake 3D by applying 1D heat diffusion in Z direction
    T(x,y,z) = T_surface(x,y) * exp(-z / decay_length)
    """
    n_layers = 8  # Voxel layers (0.2mm each → 1.6mm PCB)
    decay_fr4 = 0.5  # mm (poor thermal conductor)
    decay_copper = 2.0  # mm (good thermal conductor)
    
    temp_3d = np.zeros((256, 256, n_layers))
    
    for z_idx in range(n_layers):
        z = z_idx * 0.2  # mm
        # Use copper map to vary decay rate
        decay_map = copper_map * decay_copper + (1 - copper_map) * decay_fr4
        temp_3d[:, :, z_idx] = temp_surface * np.exp(-z / decay_map)
    
    return temp_3d

# Visualize with Plotly
fig = go.Figure(data=go.Volume(
    x=X.flatten(),
    y=Y.flatten(),
    z=Z.flatten(),
    value=temp_3d.flatten(),
    opacity=0.15,
    surface_count=20,
    colorscale='RdBu_r'
))

st.plotly_chart(fig)
```

**Time:** 1 day

---

### ✅ Week 3 Milestone
**Deliverable:** Demo now shows:
1. Static heatmap (Week 2)
2. **NEW:** Time-lapse heating animation (T=0s → 60s)
3. **NEW:** Interactive 3D thermal visualization

**Impact:** This is where the demo becomes "unforgettable"!

---

## 📅 Week 4: Polish, Performance & Deployment

**Objective:** Professional UI, example gallery, and public deployment.

### Tasks

#### 4.1 Example Gallery
**What:** Pre-loaded KiCad projects for instant demos.

**Examples to Include:**
1. **Raspberry Pi Zero HAT** (5 components, 8W total)
2. **USB-C Power Delivery Board** (10 components, 30W)
3. **Mechanical Keyboard PCB** (100 LEDs, distributed load)
4. **Arduino Shield** (3 components, 2W)
5. **Buck Converter Module** (2 MOSFETs, 15W)

**Implementation:**
```python
st.sidebar.header("📚 Example Gallery")

examples = {
    "Raspberry Pi HAT": "examples/rpi_hat.zip",
    "USB-C PD Board": "examples/usb_pd.zip",
    "Keyboard PCB": "examples/keyboard.zip",
}

selected = st.sidebar.selectbox("Load Example", list(examples.keys()))

if st.sidebar.button("Load Example"):
    pcb_data = parse_kicad(examples[selected])
    # Auto-populate analysis
```

**Time:** 1.5 days (finding projects + creating power.csv)

---

#### 4.2 Performance Comparison Card
**What:** Highlight AI speed advantage.

**Display:**
```
┌─────────────────────────────────────────┐
│  ⚡ Performance Comparison              │
├─────────────────────────────────────────┤
│  AI Inference:     48ms                 │
│  Traditional FEM:  10 minutes           │
│  Speedup:          12,500×              │
│                                         │
│  Cost per Analysis:                     │
│  AI:               $0.00                │
│  Commercial FEM:   $0.50 (cloud compute)│
└─────────────────────────────────────────┘
```

**Code:**
```python
st.sidebar.markdown("---")
st.sidebar.subheader("⚡ Performance")

inference_ms = measure_inference_time(model, test_input)
fem_estimate_min = 5 + len(pcb_data['component_list']) * 0.1

col1, col2 = st.sidebar.columns(2)
col1.metric("AI", f"{inference_ms:.0f}ms")
col2.metric("FEM", f"{fem_estimate_min:.1f}min")

st.sidebar.metric("Speedup", f"{fem_estimate_min*60000/inference_ms:.0f}×")
```

**Time:** 0.5 days

---

#### 4.3 UI/UX Polish
**What:** Professional look and feel.

**Improvements:**
- Add loading spinners with informative messages
  ```python
  with st.spinner("Parsing KiCad files..."):
      pcb_data = parse_kicad(...)
  
  with st.spinner("Running thermal simulation (AI inference)..."):
      temp_pred = model(...)
  ```

- Add progress bars for multi-step processes
- Improve error messages
  ```python
  try:
      pcb_data = parse_kicad(...)
  except GerberParseError as e:
      st.error(f"❌ Could not parse KiCad files: {e}")
      st.info("💡 Make sure your .zip contains .kicad_pcb and Gerber files")
  ```

- Add tooltips and explanations
  ```python
  st.metric("Max Temperature", "112.4°C", 
            help="Highest temperature on the PCB. Keep below 85°C for safety.")
  ```

- Consistent color scheme and spacing
- Add logo and branding

**Time:** 1 day

---

#### 4.4 Deployment
**What:** Make publicly accessible.

**Options:**

**A. Streamlit Community Cloud (Recommended)**
- Free hosting
- Automatic updates from GitHub
- 1GB RAM limit (sufficient for inference)

**Steps:**
1. Push to GitHub repo
2. Go to streamlit.io/cloud
3. Connect repo → Deploy
4. Public URL: `your-app.streamlit.app`

**B. Hugging Face Spaces**
- Free GPU access (for faster inference)
- Good for ML demos
- URL: `huggingface.co/spaces/username/pcb-heat-ai`

**Deployment Prep:**
```python
# requirements.txt
streamlit==1.28.0
torch==2.0.1
torchvision==0.15.2
numpy==1.24.3
matplotlib==3.7.2
plotly==5.16.1
pcb-tools==0.1.6
gerbonara==0.11.0
pillow==10.0.0
imageio==2.31.3

# Create .streamlit/config.toml
[server]
maxUploadSize = 50  # Allow 50MB uploads
enableXsrfProtection = false

[theme]
primaryColor = "#FF4B4B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
```

**Testing:**
- Test on mobile devices
- Test with large files (50MB zip)
- Test error handling (corrupted files, missing components)

**Time:** 1 day

---

### ✅ Week 4 Milestone
**Deliverable:** Polished, publicly deployed web application!

**URL to share:** `https://pcb-heat-ai.streamlit.app`

---

## 🎯 Final Demo Script (What to Show Investors/Users)

### 1. Opening Hook (10 seconds)
"Engineers spend hours waiting for FEM simulations that often crash. We solve this with AI."

### 2. Live Demo (90 seconds)

**Step 1:** Load Example
- Click "Raspberry Pi HAT" from gallery
- Board appears instantly

**Step 2:** Instant Analysis
- Click "Analyze PCB"
- Results appear in 2 seconds
- Highlight: "⚡ AI: 48ms vs FEM: 12 minutes"

**Step 3:** Interactive Exploration
- Show thermal heatmap overlay
- Point out hotspot: "Voltage regulator reaches 95°C"
- Scrub through time-lapse: "Watch the board heat up over 60 seconds"
- Rotate 3D view: "See heat penetrating through PCB layers"

**Step 4:** Design Iteration
- Adjust power slider: "What if we use a more efficient chip?"
- Re-analyze in 1 second
- Show temp dropped to 78°C: "Now it's safe!"

### 3. Closing Punch (20 seconds)
"Traditional FEM: $500 software, 10-minute sims, frequent crashes.  
Our AI: Free to run, instant results, never fails.  
We're turning PCB thermal analysis from a bottleneck into a design exploration tool."

---

## 📊 Success Metrics

### Technical
- [ ] Model accuracy: <5°C MAE on test set
- [ ] Inference time: <100ms per PCB
- [ ] Handles PCBs with 1-20 components
- [ ] No crashes on real-world KiCad files

### User Experience
- [ ] Upload to result: <10 seconds
- [ ] Example gallery loads instantly
- [ ] Intuitive UI (users can complete demo without instructions)
- [ ] Mobile-friendly

### Demo Impact
- [ ] "Wow" moment within 30 seconds of opening
- [ ] Shareable URL works reliably
- [ ] Example gallery shows diverse use cases
- [ ] Performance comparison is prominent

---

## 🛠️ Tech Stack Summary

| Component | Technology | Why |
|-----------|-----------|-----|
| Frontend | Streamlit | Fast prototyping, data science friendly |
| ML Framework | PyTorch | Flexible, good ecosystem |
| PCB Parsing | gerbonara, pcb-tools | Open-source Gerber parsing |
| Visualization | Matplotlib, Plotly | 2D and 3D plotting |
| FEM Solver | Custom Python FEM | Full control, no licensing |
| Deployment | Streamlit Cloud | Free, easy, reliable |
| Training | Google Colab | Free GPU access |

---

## ⚠️ Risk Mitigation

### Risk 1: KiCad Parsing Complexity
**Mitigation:** Start with Gerber files (simpler) before full .kicad_pcb parsing. Gerbers are universal and sufficient for copper layer extraction.

### Risk 2: Model Overfits to Synthetic Data
**Mitigation:** 
- Include wide variety of PCB topologies in training data
- Validate on real KiCad projects early (Week 2)
- Fine-tune on small dataset of real PCBs if needed

### Risk 3: Transient Model Training Takes Too Long
**Mitigation:** 
- Use smaller dataset (10k vs 100k samples)
- Train on Colab Pro if needed ($10/month for faster GPUs)
- Can launch Week 2 demo without transient analysis

### Risk 4: Deployment Issues
**Mitigation:**
- Test deployment early (end of Week 3)
- Have backup: Local deployment with ngrok for live demos
- Pre-record video demo as fallback

---

## 💡 Future Enhancements (Post-Launch)

1. **Multi-layer PCBs:** Handle 4-layer and 6-layer boards
2. **Thermal Vias:** Explicitly model via thermal conductivity
3. **Airflow Simulation:** Add forced convection (fan cooling)
4. **Design Suggestions:** "Move U5 3mm left to reduce hotspot by 8°C"
5. **Export Reports:** Generate PDF thermal analysis reports
6. **API Access:** REST API for integration with CAD tools
7. **Mobile App:** Native iOS/Android with camera-based PCB scanning

---

## 📚 Resources & Documentation

### Key Files
- `kicad_parser.py` - KiCad file ingestion
- `models/unet_v2.py` - U-Net architecture
- `models/convlstm.py` - Transient analysis model
- `data_generator_v2.py` - Image-based dataset generation
- `train_v2.py` - Training script
- `app_v2.py` - Main Streamlit app
- `requirements.txt` - Dependencies
- `README.md` - Project documentation

### External References
- [U-Net Paper](https://arxiv.org/abs/1505.04597)
- [ConvLSTM Paper](https://arxiv.org/abs/1506.04214)
- [pcb-tools Documentation](https://github.com/curtacircuitos/pcb-tools)
- [Streamlit Deployment Guide](https://docs.streamlit.io/streamlit-community-cloud)

---

## ✅ Week-by-Week Checklist

### Week 1
- [ ] KiCad parser working on 3 test projects
- [ ] U-Net architecture implemented and tested
- [ ] 100k image dataset generated
- [ ] Model trained to <5°C MAE
- [ ] Can process KiCad file → temperature map in Python script

### Week 2
- [ ] Streamlit app deployed locally
- [ ] File upload working (zip + CSV)
- [ ] PCB + heatmap overlay rendering correctly
- [ ] Metrics dashboard showing key stats
- [ ] Demo-able to colleague

### Week 3
- [ ] Transient dataset generated
- [ ] ConvLSTM model trained
- [ ] Time-lapse animation working
- [ ] 3D visualization interactive and smooth
- [ ] "Wow factor" achieved

### Week 4
- [ ] 5 example projects in gallery
- [ ] Performance comparison card visible
- [ ] UI polished and professional
- [ ] Deployed to public URL
- [ ] Tested on mobile and desktop
- [ ] Ready to share with investors/users!

---

**Let's build this! 🚀**
