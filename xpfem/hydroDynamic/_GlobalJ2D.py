import numpy as np

from xpfem import shapefunction


class GlobalJ2D:
    def __init__(self):
        self.ndim = 2

    # jacobian matrix for convective term in newton method
    def GJacob(self, mesh, U, V):
        elems = mesh.cells
        nodes = mesh.points
        sumElem = elems.shape[0]
        mnodeU = elems.shape[1]
        assert mnodeU == 6

        nnz = sumElem * (mnodeU * self.ndim) * (mnodeU * self.ndim)
        elemDOF = (mnodeU * self.ndim) * (mnodeU * self.ndim)

        u = np.zeros(nnz, dtype="int64")
        v = np.zeros(nnz, dtype="int64")
        a = np.zeros(nnz)
        x = np.zeros((sumElem, mnodeU))
        y = np.zeros((sumElem, mnodeU))
        for m in range(mnodeU):
            x[:, m] = nodes[elems[:, m], 0]
            y[:, m] = nodes[elems[:, m], 1]

        for elemID in range(sumElem):
            u_elem = U[elems[elemID, :]]
            v_elem = V[elems[elemID, :]]
            uu_elem = np.concatenate((u_elem, u_elem), axis=1)
            vv_elem = np.concatenate((v_elem, v_elem), axis=1)
            uu_elem = uu_elem.reshape(1, -1).T
            vv_elem = vv_elem.reshape(1, -1).T
            assert uu_elem.shape[0] == mnodeU * self.ndim
            K = self.elemJ_2D(x[elemID, :], y[elemID, :], mnodeU, uu_elem, vv_elem)

            nodeID = elems[elemID, :]
            ndfID = np.zeros(2 * mnodeU)
            ndfID[0 :: self.ndim] = nodeID * self.ndim
            ndfID[1 :: self.ndim] = nodeID * self.ndim + 1
            ddd = np.tile(ndfID, (2 * mnodeU, 1))  # meadningless tmp variable
            # TODO: reduce u, v, a length
            #  'F' means to flatten in column-major (Fortran- style) order.
            u[elemID * elemDOF : (elemID + 1) * elemDOF] = ddd.flatten("F")
            v[elemID * elemDOF : (elemID + 1) * elemDOF] = np.tile(
                ndfID, self.ndim * mnodeU
            )
            # 'C' means to flatten in row-major (C-style) order.
            a[elemID * elemDOF : (elemID + 1) * elemDOF] = K.flatten("C")
            # u = np.concatenate((u, ddd.flatten("F")))
            # v = np.concatenate((v, np.tile(ndfID, self.ndim * mnodeU)))
            # a = np.concatenate((a, K.flatten("C")))

        return u, v, a

    def elemJ_2D(self, x, y, mnodeU, uu_elem, vv_elem):
        Ke = np.zeros((mnodeU * self.ndim, mnodeU * self.ndim))
        nip = 4
        w = np.array([-27 / 96, 25 / 96, 25 / 96, 25 / 96])
        xi_coeff = np.array([1 / 3, 0.2, 0.2, 0.6])
        eta_coeff = np.array([1 / 3, 0.6, 0.2, 0.2])
        # FIXME: check 2D gauss quadrature integration result
        # SEE: https://numfactory.upc.edu/web/Calculo2/P2_Integracio/html/Integral2DQuad.html
        # WTF the weights?
        # FIXME: check 2D gauss quadrature integration result
        for i in range(nip):
            xi = xi_coeff[i]
            eta = eta_coeff[i]
            J, A, B = self.elemB_2D(x, y, xi, eta, mnodeU)

            grad_u = (
                B @ uu_elem
            )  # reconstruct velocity gradient in element [[du/dx], [du/dy]]
            grad_v = (
                B @ vv_elem
            )  # reconstruct velocity gradient in element [[dv/dx], [dv/dy]]
            Ke += (
                w[i]
                * A.T
                @ np.concatenate(
                    (grad_u.T, grad_v.T),
                    axis=0,  # concate in row direction
                )  # [[du/dx, du/dy], [dv/dx, dv/dy]]
                @ A
                * np.linalg.det(J)
            )

        return Ke

    def elemB_2D(self, x, y, xi, eta, mnodeU):
        B = np.zeros((self.ndim, self.ndim * mnodeU))
        A = np.zeros((self.ndim, self.ndim * mnodeU))
        funU = shapefunction.Shapefunc(mnodeU, self.ndim)
        DfunP = shapefunction.Dfun(mnodeU)

        N = funU.fun(xi, eta)
        N_ks, N_yt = DfunP.dfun2D(xi, eta)
        NksNyt = np.concatenate((N_ks.T, N_yt.T))  # shape: ndim x mnodeP
        xy = np.concatenate((x.reshape(1, -1), y.reshape(1, -1)))
        J = np.dot(NksNyt, xy.T)
        A[0, ::2] = N[:]
        A[1, 1::2] = N[:]
        for i in range(mnodeU):
            N_cor = np.linalg.solve(J, NksNyt[:, i])
            # 2D condition
            B[0, 2 * i] = N_cor[0]
            B[1, 2 * i + 1] = N_cor[1]
        return J, A, B
