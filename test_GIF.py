import numpy as np
import pyvista as pv

x = np.arange(-10, 10, 0.5)
y = np.arange(-10, 10, 0.5)
x, y = np.meshgrid(x, y)
r = np.sqrt(x**2 + y**2)
z = np.sin(r)

# Create and structured surface
grid = pv.StructuredGrid(x, y, z)

# Create a plotter object and set the scalars to the Z height
plotter = pv.Plotter(notebook=False, off_screen=True)
plotter.add_mesh(
    grid,
    scalars=z.ravel(),
    lighting=False,
    show_edges=True,
    scalar_bar_args={"title": "Height"},
    clim=[-1, 1],
)

# Open a gif
plotter.open_gif("wave.gif")

pts = grid.points.copy()

# Update Z and write a frame for each updated position
nframe = 15
iframe = 0
for phase in np.linspace(0, 2 * np.pi, nframe + 1)[:nframe]:
    iframe += 1
    text_actor = plotter.add_text('Frame # ' + str(iframe), color="k")
    z = np.sin(r + phase)
    pts[:, -1] = z.ravel()

    # Modify the points in place
    plotter.mesh.points = pts
    # # Explicitly call render if needed
    # plotter.render()

    # Modify the points in place
    plotter.mesh["z"] = z.ravel()
    # # Explicitly call render if needed
    # plotter.render()

    # Write a frame. This triggers a render.
    plotter.write_frame()
    plotter.remove_actor(text_actor)

# Closes and finalizes movie
plotter.close()
