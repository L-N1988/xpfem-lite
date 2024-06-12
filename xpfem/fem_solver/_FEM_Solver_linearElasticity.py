from xpfem import linearElasticity, math
from xpfem.boundary import boundaryCondition

from ._FEM_Solve import FEM_Solve

# from line_profiler import LineProfiler


class FEM_Solver_linearElasticity(FEM_Solve):
    def __init__(self):
        pass

    def FEM_steady(self, region, Numman, fix):
        mnode = region.mnode
        ndim = region.ndim
        sumNode = region.mesh.sumNode
        if ndim == 2:
            globalK = linearElasticity.GlobalK2D(mnode)
        else:
            globalK = linearElasticity.GlobalK3D(mnode)

        GK_u, GK_v, GK_a = globalK.GK(
            region
        )  # region.mesh.cells, region.mesh.points, region.umat

        nodeForce = Numman.nodeForce

        # profile = LineProfiler(globalK.GK)
        # profile.runcall(globalK.GK, region)
        # profile.print_stats()

        # 第一类边界条件
        bc = boundaryCondition()
        if fix.method == "change_1":
            GK, force = bc.boundary_1(
                GK_u, GK_v, GK_a, nodeForce, fix.dof, sumNode * ndim
            )

        # 采用scipy求解
        solve = math.solveMatrix(GK, force)
        displacement = solve.solveByScipy()

        super().__init__(GK, force, displacement)

        # super().__init__(mesh, element, quadrature)

    # def FEM_steady(self, node, elem, Ex, mu, GlobalK, nodeForce,fixNode):
    #     sumNode = node.shape[0]
    #     GK_u, GK_v, GK_a = GlobalK.GK(elem, node, Ex, mu)
    #     GK, force = self.boundary_cond(GK_u, GK_v, GK_a, nodeForce, fixNode, sumNode)
    #     displacement = sci.sparse.linalg.spsolve(GK, force)
    #     return displacement

    def FEM_dynamic(self, region, Numman, fix, alpha1, alpha2, sumTime, dt):
        mnode = region.mnode
        ndim = region.ndim
        sumNode = region.mesh.sumNode
        if ndim == 2:
            globalK = linearElasticity.GlobalK2D(mnode)
            globalM = linearElasticity.GlobalM2D(mnode)
        elif ndim == 3:
            globalK = linearElasticity.GlobalK3D(mnode)
            globalM = linearElasticity.GlobalM3D(mnode)
        else:
            pass

        GK_u, GK_v, GK_a = globalK.GK(
            region
        )  # region.mesh.cells, region.mesh.points, region.umat
        GM = globalM.GM(region)

        nodeForce = Numman.nodeForce

        # 第一类边界条件
        bc = boundaryCondition()
        if fix.method == "change_1":
            GK, force = bc.boundary_1(
                GK_u, GK_v, GK_a, nodeForce, fix.dof, sumNode * ndim
            )

        C = alpha1 * GM + alpha2 * GK
        displacement = self.Newmark(region, GK, GM, C, force, sumTime, dt)
        super().__init__(GK, force, displacement)
        # return displacement
