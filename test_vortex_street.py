import numpy as np
import pyvista as pv
import vtkmodules.all as vtk

import xpfem as fem


# TODO: mini preview mesh grid
def preview(mesh, cell_type, name):
    sumElem = mesh.sumElem
    node = mesh.points
    elem = mesh.cells
    celltypes = np.empty(sumElem, dtype=np.uint8)
    celltypes[:] = cell_type

    dargs = dict(
        cmap="coolwarm",
    )

    if cell_type == vtk.VTK_QUADRATIC_TRIANGLE:
        elemNew = elem[:, 0:6]
    elif cell_type == vtk.VTK_TRIANGLE:
        elemNew = elem[:, 0:3]

    node = np.concatenate((node, np.zeros((node.shape[0], 1), "float")), axis=1)
    head = np.ones((elemNew.shape[0], 1), int) * elemNew.shape[1]
    grid = pv.UnstructuredGrid(np.hstack((head, elemNew)), celltypes, node)

    pl = pv.Plotter()
    pl.add_mesh(grid, **dargs, show_edges=True)
    pl.background_color = "white"
    pl.add_camera_orientation_widget()
    pl.add_text(
        "sumNode = " + str(mesh.sumNode) + "\n sumElem = " + str(mesh.sumElem),
        color="k",
    )
    pl.view_xy()
    pl.show()


# Read the mesh
dir = "input/flow_around_cylinder"
# REF: https://gmsh.info/dev/doc/texinfo/gmsh.pdf#page=367
# element type 9: 6-node second order triangle (3 nodes associated with the vertices and 3 with the edges).
meshU, boundaryU = fem.mesh.readgmsh(
    dir + "/" + "NLIST_U.DAT", dir + "/" + "ELIST_U.DAT", element_type=9, dim=2
)
# element type 2: 3-node triangle
meshP, boundaryP = fem.mesh.readgmsh(
    dir + "/" + "NLIST_P.DAT", dir + "/" + "ELIST_P.DAT", element_type=2, dim=2
)

preview(meshU, vtk.VTK_QUADRATIC_TRIANGLE, "U mesh grid")
# preview(meshP, vtk.VTK_TRIANGLE, "P mesh grid")
