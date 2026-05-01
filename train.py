import torch, numpy as np, matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

# 1. GENERATE SYNTHETIC DATA (analytical solution for MULTIPLE heat sources)
def analytical_temp(x, y, power=2.0, cx=0.5, cy=0.5):
    """Temperature from a point source on 10x10cm PCB"""
    dist = np.sqrt((x - cx)**2 + (y - cy)**2)
    return power * np.exp(-dist * 0.5) * 10  # More realistic decay for PCB heat spreading

def multi_component_temp(x, y, data_row):
    """Calculate temperature from 3 heat sources (superposition principle)"""
    total_temp = 0
    for i in range(3):  # 3 components
        power = data_row[2 + i*3]
        cx = data_row[3 + i*3] * 10
        cy = data_row[4 + i*3] * 10
        total_temp += analytical_temp(x, y, power, cx, cy)
    return total_temp

# Create 5,000 random measurement points with 3 components each
# Format: x, y, power1, cx1, cy1, power2, cx2, cy2, power3, cx3, cy3
data = np.random.rand(5000, 11)
data[:, 0] *= 10  # x: 0-10 cm
data[:, 1] *= 10  # y: 0-10 cm
data[:, 2::3] *= 5   # power1, power2, power3: 0-5W

# Calculate temperature from all 3 components
temps = np.array([multi_component_temp(data[i,0], data[i,1], data[i]) for i in range(5000)])

# Convert to PyTorch tensors
X = torch.tensor(data, dtype=torch.float32)
y = torch.tensor(temps, dtype=torch.float32).reshape(-1, 1)

# 2. DEFINING NEURAL NETWORK (upgraded to multi-component)
class HeatNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(11, 64), torch.nn.ReLU(),  # 11 inputs: x, y, + 3*(power, cx, cy)
            torch.nn.Linear(64, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 32), torch.nn.ReLU(),
            torch.nn.Linear(32, 1)
        )
    
    def forward(self, x):
        return self.net(x)

model = HeatNet()

# 3. TRAIN (takes ~30 minutes on CPU)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
criterion = torch.nn.MSELoss()

print("Training on CPU...")
for epoch in range(8000):
    optimizer.zero_grad()
    pred = model(X)
    loss = criterion(pred, y)
    loss.backward()
    optimizer.step()
    
    if epoch % 100 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item():.4f}")

# 4. VISUALIZE RESULTS
plt.figure(figsize=(12, 5))

# Plot training data vs prediction
sample = X[:1000]
with torch.no_grad():
    pred_sample = model(sample).numpy()

plt.subplot(1, 2, 1)
plt.scatter(sample[:,0], sample[:,1], c=pred_sample, cmap='hot', s=5)
plt.colorbar(label='Predicted Temp (°C)')
plt.title("AI Prediction")
plt.xlabel("X (cm)"); plt.ylabel("Y (cm)")

plt.subplot(1, 2, 2)
plt.scatter(sample[:,0], sample[:,1], c=y[:1000], cmap='hot', s=5)
plt.colorbar(label='True Temp (°C)')
plt.title("Analytical Solution")
plt.xlabel("X (cm)"); plt.ylabel("Y (cm)")

plt.tight_layout()
plt.savefig('prediction.png')
print("Saved visualization to prediction.png")

# Save the trained model
torch.save(model.state_dict(), "heat_model.pth")
print("Model saved to heat_model.pth")
