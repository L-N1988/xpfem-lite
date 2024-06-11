import time

import numpy as np
import scipy as sci

from xpfem import hydroDynamic

from ._FEM_Solve import FEM_Solve


class FEM_Solver_hydroDynamic(FEM_Solve):
    def __init__(self):
        pass

    def FEM_potential(self):
        # TODO: potential flow solver
        pass

    def FEM_NS(
        self,
        meshU,
        boundaryU,
        edges_U,
        meshP,
        boundaryP,
        edges_P,
        material,
        BC_U,
        BC_P,
        sumTime,
        dt,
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
        len_sol = len_sol_u + len_sol_v + len_sol_p + len_sol_p

        sol_old = np.concatenate((BC_U.umat0, BC_U.vmat0), axis=1)
        sol_old = sol_old.reshape(1, -1).T

        fixNodeU = np.concatenate(
            ([np.unique(boundaryU[boundaryU[:, 0] == edge, 1:]) for edge in edges_U])
        )
        fixNodeP = np.concatenate(
            ([np.unique(boundaryP[boundaryP[:, 0] == edge, 1:]) for edge in edges_P])
        )
        fixNode = np.unique(
            np.concatenate(
                (
                    # only for 2 dimension
                    fixNodeU * 2,
                    fixNodeU * 2 + 1,
                    len_sol_u + len_sol_v + fixNodeP * 2,
                    len_sol_u + len_sol_v + fixNodeP * 2 + 1,
                )
            )
        )
        freeNode = np.delete(np.array(range(len_sol)), fixNode)

        # duplicate pressure in x, y term to match grad pressure in u and v equation
        tmp_p = np.concatenate((BC_P.pmat0, BC_P.pmat0), axis=1)
        tmp_p = tmp_p.reshape(1, -1).T
        sol_old = np.concatenate((sol_old, tmp_p), axis=0)
        assert sol_old.shape[0] == len_sol and sol_old.shape[1] == 1
        sol_new = sol_old

        sol_mat = np.zeros((len_sol, sumStep))
        sol_mat[:, 0] = sol_new.ravel()

        if ndim == 2:
            GK = hydroDynamic.GlobalK2D()
            GM = hydroDynamic.GlobalM2D()
            GC = hydroDynamic.GlobalConv2D()
            GJ = hydroDynamic.GlobalJ2D()
        elif ndim == 3:
            # not implement yet
            pass
        else:
            pass

        # process non-convective term: diffusion term, pressure gradient term and continuous equation
        # comment following lines to accelerate debuging
        # FIXME: function too slow!!!!
        print("Building stiffness matrix for diffusion term")
        t = time.time()
        GK_diffusion_u, GK_diffusion_v, GK_diffusion_a = GK.GK_dndn(mesh=meshU)
        GK_diffusion = sci.sparse.coo_matrix(
            (material.nu * GK_diffusion_a, (GK_diffusion_u, GK_diffusion_v)),
            shape=(len_sol, len_sol),
        ).tocsr()
        elapsed = time.time() - t
        print(f"done in {elapsed:.3f} s.")

        # TODO: remember to multiply density 1/rho
        print("Building matrix for pressure gradient term")
        t = time.time()
        GK_pressure_grad_u, GK_pressure_grad_v, GK_pressure_grad_a = GK.GK_ndn(
            mesh1=meshU, mesh2=meshP
        )
        GK_pressure_grad = sci.sparse.coo_matrix(
            (
                1 / material.rho * GK_pressure_grad_a,
                (GK_pressure_grad_u, len_sol_u + len_sol_v + GK_pressure_grad_v),
            ),
            shape=(len_sol, len_sol),
        ).tocsr()
        elapsed = time.time() - t
        print(f"done in {elapsed:.3f} s.")

        # continuity equation (bottom left corner block)
        print("Building matrix for continuity equation")
        t = time.time()
        GK_cont_u, GK_cont_v, GK_cont_a = GK.GK_ndn(mesh1=meshP, mesh2=meshU)
        GK_cont = sci.sparse.coo_matrix(
            (GK_cont_a, (len_sol_u + len_sol_v + GK_cont_u, GK_cont_v)),
            shape=(len_sol, len_sol),
        ).tocsr()
        elapsed = time.time() - t
        print(f"done in {elapsed:.3f} s.")

        # time derivative term
        print("Building mass matrix for time derivative term")
        GM_time_u, GM_time_v, GM_time_a = GM.GM_nn(mesh=meshU)
        GM_time = sci.sparse.coo_matrix(
            (GM_time_a, (GM_time_u, GM_time_v)), shape=(len_sol, len_sol)
        ).tocsr()
        elapsed = time.time() - t
        print(f"done in {elapsed:.3f} s.")

        maxIteration = 300
        tol = 1e-12  # iteration error tolerance
        GK_nc = GK_diffusion + GK_cont + GK_pressure_grad

        for t in range(1, sumStep + 1):
            # use newton method to solve nnon-linear convective term
            for n in range(maxIteration):
                u_old = sol_old[: (len_sol_u + len_sol_v)][::2]
                v_old = sol_old[: (len_sol_u + len_sol_v)][1::2]
                GC_conv_u, GC_conv_v, GC_conv_a = GC.GConv(mesh=meshU, U=u_old, V=v_old)
                GC_convec = sci.sparse.coo_matrix(
                    (GC_conv_a, (GC_conv_u, GC_conv_v)), shape=(len_sol, len_sol)
                ).tocsr()
                # assemble non-convective and convective term matrix
                K_tot = GK_nc + GC_convec

                # Jacobian matrix for newton method
                GJacob_u, GJacob_v, GJacob_a = GJ.GJacob(mesh=meshU, U=u_old, V=v_old)
                Gjacob = sci.sparse.coo_matrix(
                    (GJacob_a, (GJacob_u, GJacob_v)), shape=(len_sol, len_sol)
                ).tocsr()
                Gjacob += K_tot

                free = np.ix_(freeNode, freeNode)
                fix = np.ix_(freeNode, fixNode)
                free_sol = np.ix_(freeNode, [t - 1])
                delta = sci.sparse.linalg.spsolve(
                    A=dt * Gjacob[free] + GM_time[free],
                    b=(dt * K_tot[free] + GM_time[free]) @ sol_old[freeNode]
                    - (
                        GM_time[free] @ sol_mat[free_sol]
                        + dt * (-K_tot[fix] @ sol_old[fixNode])
                    ),
                )

                # FIXME: keep boundary node values static
                sol_new[freeNode] = sol_old[freeNode] - delta.reshape(-1, 1)
                sol_old[freeNode] = sol_new[freeNode]
                residual = np.max(abs(delta.ravel()))
                print(f"t = {t * dt}s, step = {n}, residual = {residual}.")
                if residual < tol:
                    break
            # store field values
            sol_mat[:, t] = sol_new.ravel()

        return sol_mat
