import numpy as np

from xpfem import shapefunction


class GlobalK2D:
    # TODO: merge GK_dndn and GK_ndn in one function
    def __init__(self):
        self.ndim = 2

    # matrix for diffusion term
    def GK_dndn(self, mesh):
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
            # K is symmetric matrix
            K = self.elemK_dndn2D(x[elemID, :], y[elemID, :], mnodeU)

            nodeID = elems[elemID, :]
            ndfID = np.zeros(self.ndim * mnodeU)
            ndfID[0 :: self.ndim] = nodeID * self.ndim
            ndfID[1 :: self.ndim] = nodeID * self.ndim + 1
            # TODO: reduce u, v, a length
            #  'F' means to flatten in column-major (Fortran- style) order.
            ddd = np.tile(ndfID, (self.ndim * mnodeU, 1))  # meadningless tmp variable
            u[elemID * elemDOF : (elemID + 1) * elemDOF] = ddd.flatten("F")
            v[elemID * elemDOF : (elemID + 1) * elemDOF] = np.tile(
                ndfID, self.ndim * mnodeU
            )
            # 'C' means to flatten in row-major (C-style) order.
            a[elemID * elemDOF : (elemID + 1) * elemDOF] = K.flatten("C")
            # u = np.concatenate((u, ddd.flatten("F")))
            # v = np.concatenate((v, np.tile(ndfID, self.ndim * mnodeU)))
            # a = np.concatenate((a, K.flatten("C")))  # FIXME: check result 'F' vs 'C'

        assert u.shape[0] == v.shape[0] and u.shape[0] == a.shape[0]
        return u, v, a

    def elemK_dndn2D(self, x, y, mnodeU):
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
            J, B = self.elemB_dndn2D(x, y, xi, eta, mnodeU)
            tmp = B.T @ B
            beta = np.zeros_like(Ke)
            # weird calculation
            for j in range(mnodeU):
                beta[j * self.ndim, ::2] = (
                    tmp[j * self.ndim, ::2] + tmp[j * self.ndim + 1, 1::2]
                )
                beta[j * self.ndim + 1, 1::2] = (
                    tmp[j * self.ndim, ::2] + tmp[j * self.ndim + 1, 1::2]
                )
            # Ke += w[i] * B.T @ B * np.linalg.det(J)
            Ke += w[i] * beta * np.linalg.det(J)

        return Ke

    def elemB_dndn2D(self, x, y, xi, eta, mnodeU):
        B = np.zeros((self.ndim, self.ndim * mnodeU))

        DfunU = shapefunction.Dfun(mnodeU)
        N_ks, N_yt = DfunU.dfun2D(xi, eta)
        NksNyt = np.concatenate((N_ks.T, N_yt.T))  # shape: ndim x mnodeU
        xy = np.concatenate((x.reshape(1, -1), y.reshape(1, -1)))
        J = np.dot(NksNyt, xy.T)
        for i in range(mnodeU):
            N_cor = np.linalg.solve(J, NksNyt[:, i])
            # 2D condition
            B[0, 2 * i] = N_cor[0]
            B[1, 2 * i + 1] = N_cor[1]
        return J, B

    # matrix for pressure gradient term and continuous equation
    def GK_ndn(self, mesh1, mesh2):
        # TIPs: consider pressure gradient term matrix first
        elemsU = mesh1.cells
        mnodeU = mesh1.cells.shape[1]

        elemsP = mesh2.cells
        nodesP = mesh2.points
        mnodeP = elemsP.shape[1]
        # velocity mesh has same number of elements as pressure mesh
        assert elemsU.shape[0] == elemsP.shape[0]
        sumElem = elemsP.shape[0]

        # number of nonzero items
        if mnodeP < mnodeU:
            # for pressure gradient
            nnz = sumElem * (mnodeU * self.ndim) * mnodeP
            elemDOF = (mnodeU * self.ndim) * mnodeP
        else:
            # for continuity equation
            # u is p, p is u misleading...
            nnz = sumElem * (mnodeU) * (mnodeP * self.ndim)
            elemDOF = (mnodeU) * (mnodeP * self.ndim)
        u = np.zeros(nnz, dtype="int64")
        v = np.zeros(nnz, dtype="int64")
        a = np.zeros(nnz)
        x = np.zeros((sumElem, mnodeP))
        y = np.zeros((sumElem, mnodeP))
        for m in range(mnodeP):
            x[:, m] = nodesP[elemsP[:, m], 0]
            y[:, m] = nodesP[elemsP[:, m], 1]

        for elemID in range(sumElem):
            K = self.elemK_ndn2D(x[elemID, :], y[elemID, :], mnodeU, mnodeP)

            # ndfID for P and uv respectively
            nodeID_P = elemsP[elemID, :]
            if mnodeP < mnodeU:
                nodeID_U = elemsU[elemID, :]
                ndfID_U = np.zeros(self.ndim * mnodeU)
                ndfID_U[0 :: self.ndim] = nodeID_U * self.ndim
                ndfID_U[1 :: self.ndim] = nodeID_U * self.ndim + 1

                ndfID_P = np.zeros(mnodeP)
                ndfID_P[:] = nodeID_P

                foo = np.tile(ndfID_U, (mnodeP, 1))
                bar = np.tile(ndfID_P, self.ndim * mnodeU)  # meadningless tmp variable
                # 'F' means to flatten in column-major (Fortran-style) order.
                u[elemID * elemDOF : (elemID + 1) * elemDOF] = foo.flatten("F")
                v[elemID * elemDOF : (elemID + 1) * elemDOF] = bar
                # 'C' means to flatten in row-major (C-style) order.
                a[elemID * elemDOF : (elemID + 1) * elemDOF] = K.flatten("C")
            else:
                nodeID_U = elemsU[elemID, :]
                ndfID_U = np.zeros(mnodeU)
                ndfID_U[:] = nodeID_U

                ndfID_P = np.zeros(self.ndim * mnodeP)
                ndfID_P[0 :: self.ndim] = nodeID_P * self.ndim
                ndfID_P[1 :: self.ndim] = nodeID_P * self.ndim + 1

                foo = np.tile(ndfID_U, (self.ndim * mnodeP, 1))
                bar = np.tile(ndfID_P, mnodeU)  # meadningless tmp variable
                # 'F' means to flatten in column-major (Fortran-style) order.
                u[elemID * elemDOF : (elemID + 1) * elemDOF] = foo.flatten("F")
                v[elemID * elemDOF : (elemID + 1) * elemDOF] = bar
                # 'C' means to flatten in row-major (C-style) order.
                a[elemID * elemDOF : (elemID + 1) * elemDOF] = K.flatten("C")

        assert u.shape[0] == v.shape[0] and u.shape[0] == a.shape[0]
        return u, v, a

    def elemK_ndn2D(self, x, y, mnodeU, mnodeP):
        if mnodeP < mnodeU:
            Ke = np.zeros((mnodeU * self.ndim, mnodeP))
        else:
            Ke = np.zeros((mnodeU, mnodeP * self.ndim))
        nip = 4
        w = np.array([-27 / 96, 25 / 96, 25 / 96, 25 / 96])
        xi_coeff = np.array([1 / 3, 0.2, 0.2, 0.6])
        eta_coeff = np.array([1 / 3, 0.6, 0.2, 0.2])
        # FIXME: check 2D gauss quadrature integration result
        for i in range(nip):
            xi = xi_coeff[i]
            eta = eta_coeff[i]
            J, A, B = self.elemB_ndn2D(x, y, xi, eta, mnodeU, mnodeP)
            if mnodeP < mnodeU:
                # for pressure gradient
                tmp = np.zeros((self.ndim, mnodeP))
                tmp[0, :] = B[0, ::2].ravel()
                tmp[1, :] = B[1, 1::2].ravel()
                Ke += w[i] * A.T @ tmp * np.linalg.det(J)
            else:
                # for continuity equation
                tmp = np.zeros((self.ndim, mnodeU))
                tmp[0, :] = A[0, ::2].ravel()
                tmp[1, :] = A[1, 1::2].ravel()
                Ke += w[i] * tmp.T @ B * np.linalg.det(J)

        return Ke

    def elemB_ndn2D(self, x, y, xi, eta, mnodeU, mnodeP):
        B = np.zeros((self.ndim, self.ndim * mnodeP))
        A = np.zeros((self.ndim, self.ndim * mnodeU))
        funU = shapefunction.Shapefunc(mnodeU, self.ndim)
        DfunP = shapefunction.Dfun(mnodeP)

        N = funU.fun(xi, eta)
        N_ks, N_yt = DfunP.dfun2D(xi, eta)
        NksNyt = np.concatenate((N_ks.T, N_yt.T))  # shape: ndim x mnodeP
        xy = np.concatenate((x.reshape(1, -1), y.reshape(1, -1)))
        J = np.dot(NksNyt, xy.T)  # actually this is transpose of Jacobian matrix
        # perfect, beautiful math expression !!!
        A[0, ::2] = N[:]
        A[1, 1::2] = N[:]
        for i in range(mnodeP):
            N_cor = np.linalg.solve(J, NksNyt[:, i])
            # 2D condition
            B[0, 2 * i] = N_cor[0]
            B[1, 2 * i + 1] = N_cor[1]
        return J, A, B
