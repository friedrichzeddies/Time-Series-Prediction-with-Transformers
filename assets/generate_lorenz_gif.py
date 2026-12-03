"""
Generate a clean, animated Lorenz-63 GIF for README
- Dark background
- Time-based rainbow coloring (smooth hue cycle over simulation time)
- Smooth trajectory with interpolation for fluid motion
- Shows the iconic butterfly shape with multiple loops
- Optimized for web (small file, smooth loop)
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import os

# Lorenz-63 parameters
SIGMA, RHO, BETA = 10.0, 28.0, 8.0/3.0

def lorenz63(t, state):
    x, y, z = state
    return [SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z]

# Generate high-resolution trajectory for smoothness - LONGER for more butterfly loops
print("Generating smooth Lorenz-63 trajectory (long run for full butterfly)...")
dt = 0.005  # finer timestep
t_end = 60.0  # ~15-20 loops - full butterfly densely traced
t_eval = np.arange(0, t_end, dt)
sol = solve_ivp(lorenz63, (0, t_end), [0.0, 1.0, 1.05],
                t_eval=t_eval, method='RK45', rtol=1e-9, atol=1e-12)
traj = sol.y.T
t = sol.t
print(f"Raw points: {len(traj)}")

# Further upsample with cubic interpolation for ultra-smooth animation
n_smooth = 4000
t_smooth = np.linspace(t[0], t[-1], n_smooth)
interp = interp1d(t, traj, axis=0, kind='cubic')
traj_smooth = interp(t_smooth)
N = len(traj_smooth)
print(f"Smooth points: {N}")

# Time-based coloring using inferno colormap (black->purple->red->orange->yellow)
# Map normalized time to inferno colormap for warm, intriguing colors on dark bg
cmap_inferno = plt.cm.inferno
time_norm = t_smooth / t_end  # 0 to 1
# Skip the very dark start of inferno, use 0.15 to 1.0 range for visibility
rgb_colors = cmap_inferno(0.15 + 0.85 * time_norm)[:, :3]  # drop alpha channel

# Dark background
BG = '#08080f'
fig = plt.figure(figsize=(5.5, 4.2), dpi=60, facecolor=BG)
ax = fig.add_subplot(111, projection='3d', facecolor=BG)

margin = 3
xlim = (traj_smooth[:,0].min()-margin, traj_smooth[:,0].max()+margin)
ylim = (traj_smooth[:,1].min()-margin, traj_smooth[:,1].max()+margin)
zlim = (traj_smooth[:,2].min()-margin, traj_smooth[:,2].max()+margin)

def setup_axes(ax):
    ax.set_facecolor(BG)
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.pane.fill = False
        axis.pane.set_edgecolor('#1a1a30')
        axis.pane.set_alpha(0.4)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_box_aspect([1.4, 1.4, 0.9])
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_zlim(*zlim)

setup_axes(ax)
ax.view_init(elev=18, azim=-45)

# Segments
points = traj_smooth.reshape(-1, 1, 3)
segments = np.concatenate([points[:-1], points[1:]], axis=1)

def update(frame_idx):
    frame = int(frame_idx)
    ax.clear()
    setup_axes(ax)
    # Slow, smooth rotation
    ax.view_init(elev=18, azim=-45 + frame * 0.15)
    
    if frame > 1:
        segs = segments[:frame]
        cols = rgb_colors[:frame]
        # Soft glow layer
        lc_glow = Line3DCollection(segs, colors=cols, alpha=0.12)
        lc_glow.set_linewidth(6.0)
        ax.add_collection3d(lc_glow)
        # Main crisp line
        lc = Line3DCollection(segs, colors=cols, alpha=0.95)
        lc.set_linewidth(1.8)
        ax.add_collection3d(lc)
    
    # Head with glow
    if frame > 0:
        head = traj_smooth[frame-1]
        head_color = rgb_colors[frame-1]
        ax.scatter([head[0]], [head[1]], [head[2]], c=[head_color], s=120, alpha=0.35, depthshade=False)
        ax.scatter([head[0]], [head[1]], [head[2]], c='#ffffff', s=25, alpha=1.0, edgecolors=[head_color], linewidths=1.2, depthshade=False)
    
    return []

# Frames - more frames for longer, smoother animation
n_frames = 180
frame_indices = np.linspace(0, N-1, n_frames, dtype=int)

print(f"Creating animation ({n_frames} frames)...")
ani = FuncAnimation(fig, update, frames=frame_indices, interval=40, blit=False)

output_path = os.path.join(os.path.dirname(__file__), 'lorenz63_attractor.gif')
writer = PillowWriter(fps=22, metadata={'loop': 0})
ani.save(output_path, writer=writer, dpi=150)
print(f"✅ GIF: {os.path.getsize(output_path)/1024:.1f} KB")

# Static preview
fig2 = plt.figure(figsize=(7, 5), dpi=110, facecolor=BG)
ax2 = fig2.add_subplot(111, projection='3d', facecolor=BG)
setup_axes(ax2)
ax2.view_init(elev=18, azim=-45)
lc_glow = Line3DCollection(segments, colors=rgb_colors[:-1], alpha=0.1)
lc_glow.set_linewidth(7.0)
ax2.add_collection3d(lc_glow)
lc = Line3DCollection(segments, colors=rgb_colors[:-1], alpha=0.95)
lc.set_linewidth(2.0)
ax2.add_collection3d(lc)
png_path = os.path.join(os.path.dirname(__file__), 'lorenz63_preview.png')
fig2.savefig(png_path, dpi=110, facecolor=BG, bbox_inches='tight', pad_inches=0.05)
plt.close('all')
print(f"✅ PNG: {os.path.getsize(png_path)/1024:.1f} KB")
