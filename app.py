import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
from train import HeatNet, multi_component_temp  # Updated imports

# Load trained model
model = HeatNet()
model.load_state_dict(torch.load("heat_model.pth"))
model.eval()

st.title("PCB Heat AI - Multi-Component Thermal Predictor")
st.write("Predict PCB temperature with up to 3 heat sources in real-time!")

# Sidebar controls
st.sidebar.header("Board Configuration")
num_components = st.sidebar.slider("Number of Components", 1, 3, 3)
view_mode = st.sidebar.radio("View Mode", ["2D Heatmap", "3D Surface", "3D Mesh", "3D Voxel (Interactive)"], index=3)

components = []
for i in range(num_components):
    st.sidebar.subheader(f"Component {i+1}")
    power = st.sidebar.slider(f"Power {i+1} (W)", 0.0, 5.0, 2.0 - i*0.5, 0.1, key=f"p{i}")
    cx = st.sidebar.slider(f"X Position {i+1} (cm)", 0.0, 10.0, 3.0 + i*2.0, 0.1, key=f"x{i}")
    cy = st.sidebar.slider(f"Y Position {i+1} (cm)", 0.0, 10.0, 3.0 + i*2.0, 0.1, key=f"y{i}")
    cz = st.sidebar.slider(f"Height {i+1} (cm)", 0.0, 2.0, 0.1, 0.1, key=f"z{i}")
    components.append((power, cx, cy, cz))

# Pad to 3 components (fill with zeros for unused slots)
while len(components) < 3:
    components.append((0.0, 0.0, 0.0, 0.0))

# Create grid for visualization
x = np.linspace(0, 10, 50)
y = np.linspace(0, 10, 50)
X, Y = np.meshgrid(x, y)

# Prepare input data: [x, y, p1, cx1, cy1, p2, cx2, cy2, p3, cx3, cy3]
grid_points = []
for i in range(50):
    for j in range(50):
        row = [X[i,j], Y[i,j]]
        for p, cx, cy, cz in components:
            row.extend([p, cx/10, cy/10])
        grid_points.append(row)

grid_points = np.array(grid_points)
grid_tensor = torch.tensor(grid_points, dtype=torch.float32)

# AI Prediction
with torch.no_grad():
    pred_grid = model(grid_tensor).numpy().reshape(50, 50)

# True solution
true_grid = np.zeros((50, 50))
for i in range(50):
    for j in range(50):
        true_grid[i, j] = multi_component_temp(X[i,j], Y[i,j], 
            [X[i,j], Y[i,j], components[0][0], components[0][1]/10, components[0][2]/10,
             components[1][0], components[1][1]/10, components[1][2]/10,
             components[2][0], components[2][1]/10, components[2][2]/10])

# Plot based on view mode
if view_mode == "2D Heatmap":
    # 2D Contour plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    im1 = ax1.contourf(X, Y, pred_grid, levels=20, cmap='hot')
    ax1.set_title(f"AI Prediction ({num_components} components)")
    plt.colorbar(im1, ax=ax1, label='Temp (°C)')
    ax1.set_xlabel("X (cm)"); ax1.set_ylabel("Y (cm)")
    # Mark component positions
    for i, (p, cx, cy, cz) in enumerate(components[:num_components]):
        ax1.plot(cx, cy, 'b*', markersize=15, label=f'C{i+1}: {p}W @{cz:.1f}cm')
    ax1.legend(loc='upper right', fontsize=8)

    im2 = ax2.contourf(X, Y, true_grid, levels=20, cmap='hot')
    ax2.set_title("Ground Truth (Analytical)")
    plt.colorbar(im2, ax=ax2, label='Temp (°C)')
    ax2.set_xlabel("X (cm)"); ax2.set_ylabel("Y (cm)")
    # Mark component positions
    for i, (p, cx, cy, cz) in enumerate(components[:num_components]):
        ax2.plot(cx, cy, 'b*', markersize=15)

elif view_mode == "3D Surface":
    # 3D Surface plots
    fig = plt.figure(figsize=(16, 6))
    
    # AI Prediction 3D
    ax1 = fig.add_subplot(121, projection='3d')
    surf1 = ax1.plot_surface(X, Y, pred_grid, cmap='hot', edgecolor='none', alpha=0.9)
    ax1.set_title(f"🤖 AI Prediction 3D ({num_components} components)", fontsize=12, pad=20)
    ax1.set_xlabel("X (cm)", labelpad=10)
    ax1.set_ylabel("Y (cm)", labelpad=10)
    ax1.set_zlabel("Temperature (°C)", labelpad=10)
    ax1.view_init(elev=30, azim=45)
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=5, label='Temp (°C)')
    
    # Mark component positions with vertical bars
    for i, (p, cx, cy, cz) in enumerate(components[:num_components]):
        z_val = pred_grid[np.argmin(np.abs(y - cy)), np.argmin(np.abs(x - cx))]
        ax1.plot([cx, cx], [cy, cy], [0, z_val], 'b-', linewidth=3, label=f'C{i+1}: {p}W' if i == 0 else '')
        ax1.scatter([cx], [cy], [z_val], c='blue', s=100, marker='*')
    
    # Ground Truth 3D
    ax2 = fig.add_subplot(122, projection='3d')
    surf2 = ax2.plot_surface(X, Y, true_grid, cmap='hot', edgecolor='none', alpha=0.9)
    ax2.set_title("✅ Ground Truth 3D (Analytical)", fontsize=12, pad=20)
    ax2.set_xlabel("X (cm)", labelpad=10)
    ax2.set_ylabel("Y (cm)", labelpad=10)
    ax2.set_zlabel("Temperature (°C)", labelpad=10)
    ax2.view_init(elev=30, azim=45)
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=5, label='Temp (°C)')
    
    # Mark component positions
    for i, (p, cx, cy, cz) in enumerate(components[:num_components]):
        z_val = true_grid[np.argmin(np.abs(y - cy)), np.argmin(np.abs(x - cx))]
        ax2.plot([cx, cx], [cy, cy], [0, z_val], 'b-', linewidth=3)
        ax2.scatter([cx], [cy], [z_val], c='blue', s=100, marker='*')
    
    plt.tight_layout()

else:  # 3D Mesh
    # 3D Wireframe/Mesh plots with coolwarm colormap (blue to red)
    fig = plt.figure(figsize=(16, 6))
    
    # AI Prediction 3D Mesh
    ax1 = fig.add_subplot(121, projection='3d')
    
    # Normalize colors for coolwarm (blue = cold, red = hot)
    norm = plt.Normalize(vmin=pred_grid.min(), vmax=pred_grid.max())
    colors1 = plt.cm.coolwarm(norm(pred_grid))
    
    # Plot surface with coolwarm colors and wireframe
    surf1 = ax1.plot_surface(X, Y, pred_grid, facecolors=colors1, 
                             linewidth=0.5, edgecolor='black', alpha=0.8, 
                             rstride=2, cstride=2, antialiased=True)
    
    ax1.set_title(f"🤖 AI Prediction Mesh ({num_components} components)", fontsize=12, pad=20)
    ax1.set_xlabel("X (cm)", labelpad=10)
    ax1.set_ylabel("Y (cm)", labelpad=10)
    ax1.set_zlabel("Temperature (°C)", labelpad=10)
    ax1.view_init(elev=25, azim=45)
    ax1.set_facecolor('white')
    
    # Add colorbar
    m1 = plt.cm.ScalarMappable(cmap='coolwarm', norm=norm)
    m1.set_array([])
    fig.colorbar(m1, ax=ax1, shrink=0.5, aspect=5, label='Temp (°C)')
    
    # Mark component positions with vertical bars
    for i, (p, cx, cy, cz) in enumerate(components[:num_components]):
        z_val = pred_grid[np.argmin(np.abs(y - cy)), np.argmin(np.abs(x - cx))]
        ax1.plot([cx, cx], [cy, cy], [0, z_val], 'yellow', linewidth=4, alpha=0.9)
        ax1.scatter([cx], [cy], [z_val], c='yellow', s=150, marker='*', edgecolors='black', linewidths=2)
    
    # Ground Truth 3D Mesh
    ax2 = fig.add_subplot(122, projection='3d')
    
    # Normalize colors for coolwarm
    norm2 = plt.Normalize(vmin=true_grid.min(), vmax=true_grid.max())
    colors2 = plt.cm.coolwarm(norm2(true_grid))
    
    # Plot surface with coolwarm colors and wireframe
    surf2 = ax2.plot_surface(X, Y, true_grid, facecolors=colors2, 
                             linewidth=0.5, edgecolor='black', alpha=0.8,
                             rstride=2, cstride=2, antialiased=True)
    
    ax2.set_title("✅ Ground Truth Mesh (Analytical)", fontsize=12, pad=20)
    ax2.set_xlabel("X (cm)", labelpad=10)
    ax2.set_ylabel("Y (cm)", labelpad=10)
    ax2.set_zlabel("Temperature (°C)", labelpad=10)
    ax2.view_init(elev=25, azim=45)
    ax2.set_facecolor('white')
    
    # Add colorbar
    m2 = plt.cm.ScalarMappable(cmap='coolwarm', norm=norm2)
    m2.set_array([])
    fig.colorbar(m2, ax=ax2, shrink=0.5, aspect=5, label='Temp (°C)')
    
    # Mark component positions
    for i, (p, cx, cy, cz) in enumerate(components[:num_components]):
        z_val = true_grid[np.argmin(np.abs(y - cy)), np.argmin(np.abs(x - cx))]
        ax2.plot([cx, cx], [cy, cy], [0, z_val], 'yellow', linewidth=4, alpha=0.9)
        ax2.scatter([cx], [cy], [z_val], c='yellow', s=150, marker='*', edgecolors='black', linewidths=2)
    
    plt.tight_layout()

st.pyplot(fig) if view_mode != "3D Voxel (Interactive)" else None

# 3D Voxel Interactive View with Plotly
if view_mode == "3D Voxel (Interactive)":
    st.subheader("Interactive 3D Volumetric Heat Map")
    st.write("Drag to rotate, scroll to zoom, click and drag to pan")
    
    # Create higher resolution grid for voxel visualization
    resolution = st.sidebar.slider("Resolution", 30, 100, 60)
    x_voxel = np.linspace(0, 10, resolution)
    y_voxel = np.linspace(0, 10, resolution)
    z_voxel = np.linspace(0, 5, resolution//2)  # Height dimension for volumetric view
    
    X_voxel, Y_voxel, Z_voxel = np.meshgrid(x_voxel, y_voxel, z_voxel)
    
    # Generate temperature predictions for entire 3D volume
    voxel_points = []
    for i in range(resolution):
        for j in range(resolution):
            for k in range(resolution//2):
                row = [X_voxel[i,j,k], Y_voxel[i,j,k]]
                for p, cx, cy, cz in components:
                    row.extend([p, cx/10, cy/10])
                voxel_points.append(row)
    
    voxel_tensor = torch.tensor(np.array(voxel_points), dtype=torch.float32)
    
    with torch.no_grad():
        temps_voxel = model(voxel_tensor).numpy().flatten()
    
    # Reshape to 3D volume
    temp_volume = temps_voxel.reshape(resolution, resolution, resolution//2)
    
    # Create threshold for transparency (only show hot regions)
    temp_threshold = st.sidebar.slider("Heat Threshold (°C)", 
                                       float(temp_volume.min()), 
                                       float(temp_volume.max()), 
                                       float(temp_volume.mean()))
    
    # Create plotly 3D volume visualization
    fig_voxel = go.Figure()
    
    # Add volume (isosurface for heat signatures)
    fig_voxel.add_trace(go.Volume(
        x=X_voxel.flatten(),
        y=Y_voxel.flatten(),
        z=Z_voxel.flatten(),
        value=temp_volume.flatten(),
        isomin=temp_threshold,
        isomax=temp_volume.max(),
        opacity=0.15,  # Semi-transparent
        surface_count=15,  # Number of isosurfaces
        colorscale='RdBu_r',  # Red (hot) to Blue (cold)
        colorbar=dict(
            title=dict(
                text="Temp (°C)",
                side="right",
                font=dict(size=14, color='black')
            ),
            thickness=25,
            len=0.7,
            x=1.02,
            xpad=10,
            tickfont=dict(size=12, color='black'),
            tickmode='linear',
            tick0=temp_volume.min(),
            dtick=(temp_volume.max() - temp_volume.min()) / 5
        ),
        caps=dict(x_show=False, y_show=False, z_show=False),
    ))
    
    # Add PCB board as a translucent box outline
    board_x = [0, 10, 10, 0, 0, 10, 10, 0]
    board_y = [0, 0, 10, 10, 0, 0, 10, 10]
    board_z = [0, 0, 0, 0, 0.2, 0.2, 0.2, 0.2]  # Thin board thickness
    
    # PCB board edges
    edges = [
        [0,1], [1,2], [2,3], [3,0],  # Bottom
        [4,5], [5,6], [6,7], [7,4],  # Top
        [0,4], [1,5], [2,6], [3,7]   # Vertical edges
    ]
    
    for edge in edges:
        fig_voxel.add_trace(go.Scatter3d(
            x=[board_x[edge[0]], board_x[edge[1]]],
            y=[board_y[edge[0]], board_y[edge[1]]],
            z=[board_z[edge[0]], board_z[edge[1]]],
            mode='lines',
            line=dict(color='green', width=4),
            showlegend=False,
            hoverinfo='skip'
        ))
    
    # Add component markers as glowing spheres
    for i, (p, cx, cy, cz) in enumerate(components[:num_components]):
        if p > 0:  # Only show active components
            fig_voxel.add_trace(go.Scatter3d(
                x=[cx],
                y=[cy],
                z=[cz],  # Use actual component height
                mode='markers',
                marker=dict(
                    size=15,
                    color='yellow',
                    symbol='diamond',
                    line=dict(color='black', width=2)
                ),
                name=f'Component {i+1}: {p}W @{cz:.1f}cm',
                hovertemplate=f'<b>Component {i+1}</b><br>Power: {p}W<br>Position: ({cx:.1f}, {cy:.1f}, {cz:.1f})<extra></extra>'
            ))
    
    # Update layout for better 3D visualization
    fig_voxel.update_layout(
        title=dict(
            text=f'3D Volumetric PCB Heat Map ({num_components} components)',
            x=0.5,
            xanchor='center',
            font=dict(size=18, color='black')
        ),
        scene=dict(
            xaxis=dict(title='X (cm)', range=[0, 10], showgrid=True, gridcolor='lightgray'),
            yaxis=dict(title='Y (cm)', range=[0, 10], showgrid=True, gridcolor='lightgray'),
            zaxis=dict(title='Height (cm)', range=[0, 5], showgrid=True, gridcolor='lightgray'),
            bgcolor='rgba(240, 240, 240, 0.9)',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.2)
            ),
            aspectmode='manual',
            aspectratio=dict(x=2, y=2, z=1)
        ),
        height=700,
        width=1200,
        showlegend=True,
        legend=dict(
            x=1.15,
            y=0.5,
            font=dict(size=12, color='black'),
            bgcolor='rgba(255, 255, 255, 0.9)',
            bordercolor='black',
            borderwidth=1
        ),
        hovermode='closest',
        margin=dict(l=0, r=150, t=50, b=0)
    )
    
    st.plotly_chart(fig_voxel, use_container_width=True)
    
    # Add statistics below the plot
    st.subheader("📊 Thermal Analysis")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Max Temperature", f"{temp_volume.max():.1f}°C")
    col2.metric("Min Temperature", f"{temp_volume.min():.1f}°C")
    col3.metric("Mean Temperature", f"{temp_volume.mean():.1f}°C")
    col4.metric("Hot Voxels", f"{(temp_volume > temp_threshold).sum()}")
    
    st.info("💡 **Tips:** Adjust the Heat Threshold slider to filter out cooler regions. Lower values show more of the heat distribution.")

# Statistics for matplotlib views
if view_mode != "3D Voxel (Interactive)":
    mae = np.mean(np.abs(pred_grid - true_grid))
    max_temp_pred = np.max(pred_grid)
    max_temp_true = np.max(true_grid)

    col1, col2, col3 = st.columns(3)
    col1.metric("MAE Error", f"{mae:.2f}°C")
    col2.metric("Max Temp (AI)", f"{max_temp_pred:.1f}°C")
    col3.metric("Max Temp (True)", f"{max_temp_true:.1f}°C")

    st.success(f"✅ Model accuracy: {'Excellent' if mae < 2 else 'Good' if mae < 5 else 'Acceptable'} (MAE = {mae:.2f}°C)")
