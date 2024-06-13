import numpy as np

import xpfem as fem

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
ndim, mnodeU, mnodeP = 2, 6, 3
data = np.loadtxt("vortex_street.txt")
len_sol_u = meshU.points.shape[0]
len_sol_v = meshU.points.shape[0]
len_sol_p = meshP.points.shape[0]
umat = data[: (len_sol_u + len_sol_v), :]
pmat = data[-len_sol_p:, :]

postU = fem.Post(ndim, mnodeU)
postP = fem.Post(ndim, mnodeP)

regionU = fem.Region(mesh=meshU, umat=umat, ndim=ndim, mnode=mnodeU, trcounter=0)
regionP = fem.Region(mesh=meshP, umat=pmat, ndim=ndim, mnode=mnodeP, trcounter=0)

# postU.showDisplacement(
#     region=regionU, displacement=umat[:, 80], direction="sum", scale=10
# )

# postU.showDisplacement_steps(
#     region=regionU,
#     displacement_mat=umat,
#     show_deformed=False,
#     direction="sum",
#     scale=10,
#     clim=[-1, 2],
#     name="u_mag_vortex_8s.gif",
#     title="velocity magnitude",
# )

# postU.showDisplacement_steps(
#     region=regionU,
#     displacement_mat=umat,
#     show_deformed=False,
#     direction="x",
#     scale=10,
#     clim=[0, 2.5],
#     name="u_vortex_8s.gif",
#     title="U",
# )

# postU.showDisplacement_steps(
#     region=regionU,
#     displacement_mat=umat,
#     show_deformed=False,
#     direction="y",
#     scale=10,
#     clim=[0, 0.5],
#     name="v_vortex_8s.gif",
#     title="V",
# )

# postP.showScalar(region=regionP, scalar=pmat[:, 80], name="Pressure field")

postP.showScalar_steps(
    region=regionP,
    scalar_mat=pmat,
    name="pressure",
    gifname="pressure_vortex_8s.gif",
    clim=[-0.3, 0.3],
)
