import numpy as np

import xpfem as fem

# read the mesh
dir = "input/3D_beam"
mesh = fem.mesh.readtxt(dir + "/" + "NLIST.DAT", dir + "/" + "ELIST.DAT", dim=3)
# Define Sets
set = {"set1": np.arange(0, mesh.sumElem)}

# Define time
sumTime = 1
dt = 0.01

# Define dynamic parameters
alpha1, alpha2 = 0, 0  # 瑞利阻尼系数

# Define Material
mat1 = fem.LinearElastic(E=200000, nu=0.3, rho=1)
part = {"set1": mat1}  # part 与 set对应
umat = fem.CreatMat(part, set)

ndim, mnode = 3, 8
trcounter = 0

# 有限元区域
region = fem.Region(mesh, umat, ndim, mnode, trcounter)
# 压力边界条件
Numman = fem.transPress(mnode, ndim)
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
np.savetxt("dynamic_3Dbeam.csv", Fe_analysis.u)  # save displacement in time

# 后处理
post = fem.Post(ndim, mnode)
# post.showDisplacement(
#     region, Fe_analysis.u[:, 0], direction="sum"
# )  # direction: x,y,z,sum,all
post.showDisplacement_steps(
    region,
    Fe_analysis.u,
    direction="sum",
    show_deformed=True,
    scale=1e-2,
    show_shade=False,
    opacity=0.1,
    name="dynamic_3Dbeam.gif",
)  # direction: x,y,z,sum,all

# # 后处理
# post = fem.Post(ndim, mnode)
# post.showDisplacement(
#     region,
#     Fe_analysis.u,
#     direction="sum",
#     show_deformed=True,
#     scale=1.0,
#     show_shade=True,
#     opacity=0.2,
# )  # direction: x,y,z,sum,all
