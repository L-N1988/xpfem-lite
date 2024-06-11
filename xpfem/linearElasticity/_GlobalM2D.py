import numpy as np
import scipy as sci

from xpfem import shapefunction


class GlobalM2D:
    def __init__(self, mnode):
        self.Dfun = shapefunction.Dfun(mnode)
        self.shapefunc = shapefunction.Shapefunc(mnode, 2)
        self.mnode = mnode
        self.ndim = 2

    def GM(self, region):
        elem = region.mesh.cells
        ndim = region.ndim
        node = region.mesh.points
        umat = region.umat
        sumNode = region.mesh.sumNode

        assert ndim == 2

        sumElem = elem.shape[0]

        nnz = sumElem * (self.mnode * ndim) * (self.mnode * ndim)

        u = np.zeros(nnz, dtype="int64")
        v = np.zeros(nnz, dtype="int64")
        a = np.zeros(nnz)
        x = np.zeros((sumElem, self.mnode))
        y = np.zeros((sumElem, self.mnode))
        for m in range(1, self.mnode + 1):
            x[:, m - 1] = node[elem[:, m - 1], 0]
            y[:, m - 1] = node[elem[:, m - 1], 1]
        # 按照单元进行循环
        for name in umat.nameList:
            for elemID in umat.set[name]:
                Me = self.elemM2D(x[elemID, :], y[elemID, :], umat.part[name].rho)

                nodeID = elem[elemID, :]
                ndfID = np.zeros(self.ndim * self.mnode)
                ndfID[0::2] = nodeID * self.ndim
                ndfID[1::2] = nodeID * self.ndim + 1
                tmp = np.tile(ndfID, (self.ndim * self.mnode, 1))
                # FIXME: not concate vector, assign values directly
                u = np.concatenate((u, tmp.flatten("F")))
                v = np.concatenate((v, np.tile(ndfID, self.ndim * self.mnode)))
                a = np.concatenate((a, Me.flatten("C")))

        M = sci.sparse.coo_matrix(
            (a, (u, v)), shape=(sumNode * ndim, sumNode * ndim)
        ).tocsr()
        return M

    def elemM2D(self, x, y, rho):
        Me = np.zeros((self.mnode * self.ndim, self.mnode * self.ndim))

        nip = 3
        ks = np.array([-0.774596669241483, 0, 0.774596669241483])
        w = np.array([0.55555555555556, 0.888888888888888889, 0.55555555555556])

        for m in range(1, nip + 1):
            for n in range(1, nip + 1):
                J, B = self.elemB2D(x, y, ks[n - 1], ks[m - 1])
                Me = Me + w[m - 1] * w[n - 1] * B.T @ B * np.linalg.det(J) * rho
        return Me

    def elemB2D(self, x, y, ks, yt):
        # REF: https://www.lusas.com/user_area/theory/evaluating_the_mass_matrix.html
        # 2 rows, one for x forces, one for y forces
        B = np.zeros((self.ndim, self.ndim * self.mnode))
        N = self.shapefunc.fun(ks, yt)
        N_ks, N_yt = self.Dfun.dfun2D(ks, yt)
        NksNyt = np.concatenate((N_ks.T, N_yt.T))
        xy = np.concatenate((x.reshape(1, -1), y.reshape(1, -1)))
        J = np.dot(NksNyt, xy.T)
        B[0, ::2] = N[:]
        B[1, 1::2] = N[:]
        return J, B
