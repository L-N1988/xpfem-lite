import numpy as np

import xpfem as fem

# Read the mesh
dir = "input/dynamic"
mesh = fem.mesh.readtxt(dir + "/" + "NLIST.DAT", dir + "/" + "ELIST.DAT", dim=2)
# Define Sets
set = {"set1": np.arange(0, mesh.sumElem)}

# Define time
sumTime = 1
dt = 0.01

# Define dynamic parameters
alpha1, alpha2 = 0, 0  # 瑞利阻尼系数

# Define Material
mat1 = fem.LinearElasticPlaneStress(E=200000, nu=0.3, rho=1)
part = {"set1": mat1}  # part 与 set对应
umat = fem.CreatMat(part, set)

ndim, mnode = 2, 4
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
np.savetxt(
    "test_dynamic.csv", Fe_analysis.u, delimiter=","
)  # save displacement in time

# 后处理
post = fem.Post(ndim, mnode)
# # post.showDisplacement(region,Fe_analysis.u,direction = 'sum') # direction: x,y,z,sum,all
post.showDisplacement_steps(
    region,
    Fe_analysis.u,
    direction="sum",
    show_deformed=True,
    scale=30.0,
    show_shade=False,
    opacity=0.1,
    clim=[0, 1e-3],
)  # direction: x,y,z,sum,all

# ux = Fe_analysis.u[0::3]
# uy = Fe_analysis.u[1::3]
# uz = Fe_analysis.u[2::3]
# post.showScalar(region,uy,name='uy')
