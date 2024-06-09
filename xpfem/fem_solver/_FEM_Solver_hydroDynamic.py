from xpfem import hydroDynamic

from ._FEM_Solve import FEM_Solve


class FEM_Solver_hydroDynamic(FEM_Solve):
    def __init__(self):
        pass

    def FEM_potential(self):
        # TODO: potential flow solver
        pass

    def FEM_NS(
        self, meshU, boundaryU, meshP, boundaryP, material, BC_U, BC_P, sumTime, dt
    ):
        mnodeU = meshU.cells.shape[1]
        assert mnodeU == 6
        mnodeP = meshP.cells.shape[1]
        assert mnodeP == 3
        ndim = meshU.points.shape[1]

        if ndim == 2:
            GK = hydroDynamic.GlobalK2D()
            GM = hydroDynamic.GlobalM2D()
        else:
            pass

        # process non-convective term: diffusion term, pressure gradient term and continuous equation
        # TODO: remember to multiply viscosity nu
        # comment following lines to accelerate debuging
        # GK_diffusion_u, GK_diffusion_v, GK_diffusion_a = GK.GK_dndn(mesh=meshU)
        # TODO: remember to multiply density 1/rho
        # GK_pressure_grad_u, GK_pressure_grad_v, GK_pressure_grad_a = GK.GK_ndn(
        #     mesh1=meshU, mesh2=meshP
        # )
        # continuity equation
        # GK_cont_u, GK_cont_v, GK_cont_a = GK.GK_ndn(mesh1=meshP, mesh2=meshU)

        # process time derivative term
        GM_time_u, GM_time_v, GM_time_a = GM.GM_nn(mesh=meshU)

        # newton method solve convective term
        pass
