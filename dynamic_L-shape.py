import numpy as np
import pyvista as pv
import vtkmodules.all as vtk

import xpfem as fem


def preview2D(mesh, cell_type, name):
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
    elif cell_type == vtk.VTK_QUADRATIC_QUAD:
        elemNew = elem[:, :8]

    node = np.concatenate((node, np.zeros((node.shape[0], 1), "float")), axis=1)
    head = np.ones((elemNew.shape[0], 1), int) * elemNew.shape[1]
    grid = pv.UnstructuredGrid(np.hstack((head, elemNew)), celltypes, node)

    pl = pv.Plotter()
    pl.add_mesh(grid, **dargs, show_edges=True)
    pl.background_color = "white"
    pl.add_camera_orientation_widget()
    # TODO: text use mesh class string: str = print(grid)
    pl.add_text(
        name
        + "\n"
        + "sumNode = "
        + str(mesh.sumNode)
        + "\n"
        + "sumElem = "
        + str(mesh.sumElem),
        color="k",
    )
    pl.view_xy()
    pl.show()


# Read the mesh
dir = "input/L-shape"
mesh = fem.mesh.readtxt(dir + "/" + "NLIST.DAT", dir + "/" + "ELIST.DAT", dim=2)
# Define Sets
set = {"set1": np.arange(0, mesh.sumElem)}

# preview2D(mesh, vtk.VTK_QUADRATIC_QUAD, "mesh grid")

# Define time
sumTime = 1
dt = 0.01

# Define dynamic parameters
alpha1, alpha2 = 0, 0  # 瑞利阻尼系数

# Define Material
mat1 = fem.LinearElasticPlaneStress(E=30e6, nu=0.27, rho=1)
part = {"set1": mat1}  # part 与 set对应
umat = fem.CreatMat(part, set)

ndim, mnode = 2, 8
trcounter = 0

# 有限元区域
region = fem.Region(mesh, umat, ndim, mnode, trcounter)
# 压力边界条件
Numman = fem.transPress(mnode, ndim, dir)
Numman.loadPress(filename=dir + "/" + "press.dat")
Numman.transpress(mesh.points, mesh.cells)

# 位移边界条件
fix = fem.fixBoundary(ndim, method="change_1")
fix.loadFix(filename=dir + "/" + "fixNode.DAT")
fix.fixValue()

# 创建FEM求解
Fe_analysis = fem.FEM_Solver_linearElasticity()
Fe_analysis.FEM_dynamic(region, Numman, fix, alpha1, alpha2, sumTime, dt)

# 后处理
np.savetxt("L-shape.csv", Fe_analysis.u, delimiter=",")  # save displacement in time

# 后处理
post = fem.Post(ndim, mnode)
post.showDisplacement(
    region, Fe_analysis.u[:, 0], direction="sum"
)  # direction: x,y,z,sum,all
# post.showDisplacement_steps(
#     region,
#     Fe_analysis.u,
#     direction="sum",
#     show_deformed=True,
#     scale=1e-1,
#     show_shade=False,
#     opacity=0.1,
#     name="L-shape.gif",
#     clim=[0, 0.1],
# )  # direction: x,y,z,sum,all

# ux = Fe_analysis.u[0::3]
# uy = Fe_analysis.u[1::3]
# uz = Fe_analysis.u[2::3]
# post.showScalar(region,uy,name='uy')
