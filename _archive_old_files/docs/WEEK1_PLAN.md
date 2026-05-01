# Week 1 Implementation Plan: Multi-Component Support

## Goal
Enable the model to handle 2-10 heat sources per PCB instead of just 1.

## Changes Required

### 1. Update Data Generation (train.py)
```python
# OLD: Single component
data = np.random.rand(5000, 5)  # x, y, power, cx, cy

# NEW: Multiple components (use max padding)
MAX_COMPONENTS = 10
data = np.zeros((5000, 2 + MAX_COMPONENTS * 3))  # x, y, [power1, cx1, cy1, power2, ...]
num_components = np.random.randint(1, MAX_COMPONENTS+1, size=5000)

# Temperature is sum of all component contributions
temps = np.zeros(5000)
for i in range(5000):
    for comp_idx in range(num_components[i]):
        power = data[i, 2 + comp_idx*3]
        cx = data[i, 2 + comp_idx*3 + 1] * 10
        cy = data[i, 2 + comp_idx*3 + 2] * 10
        temps[i] += analytical_temp(data[i,0], data[i,1], power, cx, cy)
```

### 2. Update Model Architecture
```python
# OLD: 5 inputs
torch.nn.Linear(5, 32)

# NEW: Variable inputs (use attention or padding)
torch.nn.Linear(2 + MAX_COMPONENTS * 3, 64)  # Bigger network needed

# OR use component embedding:
class MultiComponentNet(nn.Module):
    def __init__(self):
        self.query_encoder = nn.Linear(2, 32)  # x, y position
        self.component_encoder = nn.Linear(3, 32)  # power, cx, cy
        self.attention = nn.MultiheadAttention(32, 4)
        self.decoder = nn.Linear(32, 1)
```

### 3. Update Test Cases
- Test with 1 component (should match current model)
- Test with 2 components at opposite corners
- Test with 10 random components
- Verify temperature superposition principle

## Expected Results
- MAE should stay <1°C
- Model should handle variable # of components
- Prediction time: <100ms per board

## Time Estimate
- Code changes: 4 hours
- Training: 2 hours
- Testing: 2 hours
- Total: 1 day
