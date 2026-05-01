import torch, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train import HeatNet, analytical_temp, multi_component_temp

# Load your trained model
model = HeatNet()
model.load_state_dict(torch.load("heat_model.pth"))
model.eval()
print("✅ Model loaded successfully!")

# 1. TEST 1: Same component setup, NEW positions
print("\n--- Test 1: Generalization to new locations (3 components) ---")
test_data = np.random.rand(2000, 11)  # 2,000 new random points with 3 components
test_data[:, 0] *= 10  # x
test_data[:, 1] *= 10  # y
# Component 1: Fixed at (3cm, 3cm) with 2.0W
test_data[:, 2] = 2.0
test_data[:, 3] = 0.3
test_data[:, 4] = 0.3
# Component 2: Fixed at (7cm, 7cm) with 1.5W
test_data[:, 5] = 1.5
test_data[:, 6] = 0.7
test_data[:, 7] = 0.7
# Component 3: Fixed at (5cm, 2cm) with 1.0W
test_data[:, 8] = 1.0
test_data[:, 9] = 0.5
test_data[:, 10] = 0.2

X_test = torch.tensor(test_data, dtype=torch.float32)
y_true = np.array([multi_component_temp(test_data[i,0], test_data[i,1], test_data[i]) for i in range(2000)])

# Predict
with torch.no_grad():
    y_pred = model(X_test).numpy().flatten()

# Calculate errors
mae = np.mean(np.abs(y_pred - y_true))
max_error = np.max(np.abs(y_pred - y_true))
print(f"Mean Absolute Error: {mae:.2f}°C")
print(f"Max Error: {max_error:.2f}°C")
print(f"True temp range: [{y_true.min():.2f}, {y_true.max():.2f}]°C")
print(f"Predicted temp range: [{y_pred.min():.2f}, {y_pred.max():.2f}]°C")
print(f"Mean true temp: {y_true.mean():.2f}°C")
print(f"Mean predicted temp: {y_pred.mean():.2f}°C")

# 2. TEST 2: Extrapolation (higher power on component 1)
print("\n--- Test 2: Extrapolation to 6W on component 1 (trained on 0-5W) ---")
extreme_data = test_data.copy()
extreme_data[:, 2] = 6.0  # 6W on component 1 (model never saw this!)
X_extreme = torch.tensor(extreme_data, dtype=torch.float32)
y_extreme_true = np.array([multi_component_temp(extreme_data[i,0], extreme_data[i,1], extreme_data[i]) for i in range(2000)])

with torch.no_grad():
    y_extreme_pred = model(X_extreme).numpy().flatten()

extreme_mae = np.mean(np.abs(y_extreme_pred - y_extreme_true))
print(f"Extrapolation MAE: {extreme_mae:.2f}°C")

# 3. VISUALIZE ERRORS (where does model fail?)
plt.figure(figsize=(15, 4))

# Plot 1: Prediction vs Truth for Test 1
plt.subplot(1, 3, 1)
plt.scatter(y_true, y_pred, alpha=0.3, s=5)
plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
plt.xlabel("True Temperature (°C)")
plt.ylabel("Predicted Temperature (°C)")
plt.title(f"Test 1: Predictions vs Truth\nMAE = {mae:.2f}°C")

# Plot 2: Error heatmap
plt.subplot(1, 3, 2)
# Create a proper grid for visualization
grid_points = 50
x_grid = np.linspace(0, 10, grid_points)
y_grid = np.linspace(0, 10, grid_points)
X_grid, Y_grid = np.meshgrid(x_grid, y_grid)
grid_data = np.zeros((grid_points * grid_points, 11))
grid_data[:, 0] = X_grid.flatten()
grid_data[:, 1] = Y_grid.flatten()
# Same 3 components as test
grid_data[:, 2] = 2.0
grid_data[:, 3] = 0.3
grid_data[:, 4] = 0.3
grid_data[:, 5] = 1.5
grid_data[:, 6] = 0.7
grid_data[:, 7] = 0.7
grid_data[:, 8] = 1.0
grid_data[:, 9] = 0.5
grid_data[:, 10] = 0.2
X_grid_tensor = torch.tensor(grid_data, dtype=torch.float32)
y_grid_true = np.array([multi_component_temp(grid_data[i,0], grid_data[i,1], grid_data[i]) for i in range(len(grid_data))])
with torch.no_grad():
    y_grid_pred = model(X_grid_tensor).numpy().flatten()
error_map = (y_grid_pred - y_grid_true).reshape(grid_points, grid_points)
plt.imshow(error_map, cmap='coolwarm', origin='lower', extent=[0, 10, 0, 10], vmin=-5, vmax=5)
plt.colorbar(label='Error (°C)')
plt.xlabel('X (cm)')
plt.ylabel('Y (cm)')
plt.title("Error Heatmap (3 components)\n(Blue = underpredict, Red = overpredict)")

# Plot 3: Extrapolation test
plt.subplot(1, 3, 3)
plt.scatter(y_extreme_true, y_extreme_pred, alpha=0.3, s=5)
plt.plot([y_extreme_true.min(), y_extreme_true.max()], 
         [y_extreme_true.min(), y_extreme_true.max()], 'r--')
plt.xlabel("True Temperature (°C)")
plt.ylabel("Predicted Temperature (°C)")
plt.title(f"Test 2: 6W Extrapolation\nMAE = {extreme_mae:.2f}°C")

plt.tight_layout()
plt.savefig('test_results.png')
print("\n📊 Saved detailed test results to 'test_results.png'")
