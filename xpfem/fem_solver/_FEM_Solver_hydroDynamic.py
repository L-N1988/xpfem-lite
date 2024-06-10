import numpy as np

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
        sumStep = int(sumTime // dt)
        mnodeU = meshU.cells.shape[1]
        assert mnodeU == 6
        mnodeP = meshP.cells.shape[1]
        assert mnodeP == 3
        ndim = meshU.points.shape[1]
        len_sol_u, len_sol_v, len_sol_p = (
            BC_U.umat0.shape[0],
            BC_U.vmat0.shape[0],
            BC_P.pmat0.shape[0],
        )
        len_sol = len_sol_u + len_sol_v + len_sol_p

        sol_old = np.concatenate((BC_U.umat0, BC_U.vmat0), axis=1)
        sol_old = sol_old.reshape(1, -1).T
        sol_old = np.concatenate((sol_old, BC_P.pmat0), axis=0)
        assert sol_old.shape[0] == len_sol
        sol_new = sol_old

        sol_mat = np.zeros((len_sol, sumStep))
        sol_mat[:, 0] = sol_new.ravel()

        if ndim == 2:
            GK = hydroDynamic.GlobalK2D()
            GM = hydroDynamic.GlobalM2D()
            GC = hydroDynamic.GlobalConv2D()
            GJ = hydroDynamic.GlobalJ2D()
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
        # continuity equation (bottom left corner block)
        # GK_cont_u, GK_cont_v, GK_cont_a = GK.GK_ndn(mesh1=meshP, mesh2=meshU)

        # process time derivative term
        # GM_time_u, GM_time_v, GM_time_a = GM.GM_nn(mesh=meshU)

        # newton method solve convective term
        maxIteration = 300
        tol = 1e-12  # iteration error tolerance
        for t in range(1, sumStep + 1):
            for n in range(maxIteration):
                u_old = sol_old[: (len_sol_u + len_sol_v)][::2]
                v_old = sol_old[: (len_sol_u + len_sol_v)][1::2]
                # GC_conv_u, GC_conv_v, GC_conv_a = GC.GConv(mesh=meshU, U=u_old, V=v_old)
                GJacob_u, GJacob_v, GJacob_a = GJ.GJacob(mesh=meshU, U=u_old, V=v_old)
                # TODO: assemble matrix GK_diffusion + GK_continuoty + GK_conv

                # FIXME: keep boundary node values static
                delta = 0
                sol_new = sol_old - delta
                sol_old = sol_new
                residual = np.max(abs(delta))
                print(f"t = {t * dt}, step = {n}, residual = {residual}.")
                if residual < tol:
                    break
            pass
        pass
