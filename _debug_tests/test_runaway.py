"""
Quick test: Load trained model and test thermal runaway prediction
"""
import torch
import pickle
import numpy as np
from train_runaway import RunawayNet

# Load model
model = RunawayNet()
try:
    model.load_state_dict(torch.load('runaway_model_small.pth', weights_only=True))
    print("✅ Model loaded successfully from runaway_model_small.pth")
except:
    print("⚠️  No trained model found. Using untrained model for structure test.")

model.eval()

# Create test input (example PCB design)
#  [x_norm, y_norm, power1, cx1, cy1, power2, cx2, cy2, power3, cx3, cy3]
x_pos = 0.5  # Center of board (normalized)
y_pos = 0.5
power = 15.0  # 15W component
comp_x = 0.5
comp_y = 0.5

test_input = torch.tensor([[x_pos, y_pos, power, comp_x, comp_y,
                            0, 0, 0,  # No second component
                            0, 0, 0]], dtype=torch.float32)  # No third component

# Run prediction
with torch.no_grad():
    outputs = model(test_input)
    
    temp = outputs['temperature'].item()
    stability_prob = outputs['stability'].item()
    ttr = outputs['time_to_runaway'].item()
    
    print("\n🔥 Thermal Runaway Oracle Prediction:")
    print(f"  Input: {power}W component at center of board")
    print(f"  Predicted Temperature: {temp:.1f}°C")
    print(f"  Stability Probability: {stability_prob:.3f}")
    print(f"  Stable: {'YES ✅' if stability_prob > 0.5 else 'NO ⚠️ RUNAWAY RISK'}")
    if stability_prob < 0.5:
        print(f"  Estimated Time-to-Runaway: {ttr:.1f} seconds")
    
    print("\n⚡ Inference speed test...")
    import time
    start = time.time()
    for _ in range(1000):
        _ = model(test_input)
    elapsed = (time.time() - start) / 1000
    print(f"  Average inference time: {elapsed*1000:.2f}ms")
    print(f"  vs FEM simulation: ~45 minutes (2,700,000ms)")
    print(f"  Speedup: {2700000 / (elapsed*1000):.0f}x faster! 🚀")
