import numpy as np
import scipy as sci

from xpfem import math, shapefunction


class GlobalM3D:
    def __init__(self, mnode):
        self.Dfun = shapefunction.Dfun(mnode)
        self.shapefunc = shapefunction.Shapefunc(mnode, 3)
        self.mnode = mnode
        self.ndim = 3

    def GM(self, region):
        elem = region.mesh.cells
        ndim = region.ndim
        node = region.mesh.points
        umat = region.umat
        sumNode = region.mesh.sumNode

        assert ndim == 3

        sumElem = elem.shape[0]

        nnz0 = (self.mnode * ndim) * (self.mnode * ndim)
        nnz = sumElem * nnz0

        u = np.zeros(nnz, dtype="int64")
        v = np.zeros(nnz, dtype="int64")
        a = np.zeros(nnz)
        x = np.zeros((sumElem, self.mnode))
        y = np.zeros((sumElem, self.mnode))
        z = np.zeros((sumElem, self.mnode))
        for m in range(1, self.mnode + 1):
            x[:, m - 1] = node[elem[:, m - 1], 0]
            y[:, m - 1] = node[elem[:, m - 1], 1]
            z[:, m - 1] = node[elem[:, m - 1], 2]

        # FIXME: check 高斯积分 integration order
        self.gauss_int = math.gauss_legendre(intOrder=2, dim=3)

        # 按照单元进行循环
        ID = 0
        for name in umat.nameList:
            for elemID in umat.set[name]:
                Me = self.elemM3D(
                    x[elemID, :], y[elemID, :], z[elemID, :], umat.part[name].rho
                )

                nodeID = elem[elemID, :]
                ndfID = np.zeros(self.ndim * self.mnode)
                ndfID[0::3] = nodeID * self.ndim
                ndfID[1::3] = nodeID * self.ndim + 1
                ndfID[2::3] = nodeID * self.ndim + 2
                tmp = np.tile(ndfID, (self.ndim * self.mnode, 1))
                u[nnz0 * ID : nnz0 * (ID + 1)] = tmp.flatten("F")
                v[nnz0 * ID : nnz0 * (ID + 1)] = np.tile(ndfID, self.ndim * self.mnode)
                a[nnz0 * ID : nnz0 * (ID + 1)] = Me.flatten("C")
                ID += 1

        M = sci.sparse.coo_matrix(
            (a, (u, v)), shape=(sumNode * ndim, sumNode * ndim)
        ).tocsr()
        return M

    def elemM3D(self, x, y, z, rho):
        Me = np.zeros((self.mnode * self.ndim, self.mnode * self.ndim))

        for i in range(len(self.gauss_int.points)):
            xi, eta, zeta = self.gauss_int.points[i]
            weight = self.gauss_int.weights[i]
            J, B = self.elemB3D(x, y, z, xi, eta, zeta)
            Me += weight * B.T @ B * np.linalg.det(J) * rho
        return Me

    def elemB3D(self, x, y, z, ks, yt, zt):
        # REF: https://www.lusas.com/user_area/theory/evaluating_the_mass_matrix.html
        # 3 rows, one for x forces, one for y forces and one for z force
        B = np.zeros((self.ndim, self.ndim * self.mnode))
        N = self.shapefunc.fun(ks, yt, zt)
        N_ks, N_yt, N_zt = self.Dfun.dfun3D(ks, yt, zt)
        NksNytNzt = np.concatenate((N_ks.T, N_yt.T, N_zt.T))
        xyz = np.concatenate((x.reshape(1, -1), y.reshape(1, -1), z.reshape(1, -1)))
        J = np.dot(NksNytNzt, xyz.T)
        B[0, ::3] = N[:]
        B[1, 1::3] = N[:]
        B[2, 2::3] = N[:]
        return J, B
