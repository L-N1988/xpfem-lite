import numpy as np

from xpfem import shapefunction


class GlobalM2D:
    def __init__(self):
        self.ndim = 2

    def GM_nn(self, mesh):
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
            K = self.elemK_nn2D(x[elemID, :], y[elemID, :], mnodeU)

            nodeID = elems[elemID, :]
            ndfID = np.zeros(2 * mnodeU)
            ndfID[0 :: self.ndim] = nodeID * self.ndim
            ndfID[1 :: self.ndim] = nodeID * self.ndim + 1
            ddd = np.tile(ndfID, (2 * mnodeU, 1))  # meadningless tmp variable
            # TODO: reduce u, v, a length
            #  'F' means to flatten in column-major (Fortran-style) order.
            u[elemID * elemDOF : (elemID + 1) * elemDOF] = ddd.flatten("F")
            v[elemID * elemDOF : (elemID + 1) * elemDOF] = np.tile(
                ndfID, self.ndim * mnodeU
            )
            # 'C' means to flatten in row-major (C-style) order.
            a[elemID * elemDOF : (elemID + 1) * elemDOF] = K.flatten("C")
            # u = np.concatenate((u, ddd.flatten("F")))
            # v = np.concatenate((v, np.tile(ndfID, self.ndim * mnodeU)))
            # a = np.concatenate((a, K.flatten("C")))  # row-major order

        return u, v, a

    def elemK_nn2D(self, x, y, mnodeU):
        Ke = np.zeros((mnodeU * self.ndim, mnodeU * self.ndim))
        nip = 4
        w = np.array([-27 / 96, 25 / 96, 25 / 96, 25 / 96])
        xi_coeff = np.array([1 / 3, 0.2, 0.2, 0.6])
        eta_coeff = np.array([1 / 3, 0.6, 0.2, 0.2])
        # FIXME: check 2D gauss quadrature integration result
        # SEE: https://numfactory.upc.edu/web/Calculo2/P2_Integracio/html/Integral2DQuad.html
        # WTF the weights?
        for i in range(nip):
            xi = xi_coeff[i]
            eta = eta_coeff[i]
            J, B = self.elemB_nn2D(x, y, xi, eta, mnodeU)
            Ke += w[i] * B.T @ B * np.linalg.det(J)

        return Ke

    def elemB_nn2D(self, x, y, xi, eta, mnodeU):
        B = np.zeros((self.ndim, self.ndim * mnodeU))
        funU = shapefunction.Shapefunc(mnodeU, self.ndim)
        DfunU = shapefunction.Dfun(mnodeU)

        N = funU.fun(xi, eta)
        N_ks, N_yt = DfunU.dfun2D(xi, eta)
        NksNyt = np.concatenate((N_ks.T, N_yt.T))  # shape: ndim x mnodeU
        xy = np.concatenate((x.reshape(1, -1), y.reshape(1, -1)))
        J = np.dot(NksNyt, xy.T)
        B[0, ::2] = N[:]
        B[1, 1::2] = N[:]
        return J, B
