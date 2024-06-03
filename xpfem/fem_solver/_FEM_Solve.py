import numpy as np
from scipy.sparse.linalg import spsolve


class FEM_Solve:
    def __init__(self, GK, F, u):
        self.GK = GK
        self.F = F
        self.u = u

    def Newmark(self, region, K, M, C, F, sumTime, dt):
        beta, gamma = 0.25250625, 0.505
        sumStep = np.floor(sumTime / dt).astype(int)
        ndim = region.ndim
        sumNode = region.mesh.sumNode

        x = np.zeros((sumNode * ndim, sumStep))
        xn = np.zeros((sumNode * ndim, 1))
        vn = xn

        an = spsolve(M, F - C @ vn - K @ xn)  # TODO: make sure return is a matrix
        # FIXME: b is matrix, but spsolve doesn't return a matrix
        an = an.reshape(-1, 1)  # augment one shape dimension

        # NewMark beta method coeffs
        a0 = 1 / (beta * dt**2)
        a1 = gamma / (beta * dt)
        a2 = 1 / (beta * dt)
        a3 = 1 / (2 * beta) - 1
        a4 = gamma / beta - 1
        a5 = dt / 2 * (gamma / beta - 2)
        a6 = dt * (1 - gamma)
        a7 = gamma * dt

        # 计算等效刚度矩阵
        K = K + a0 * M + a1 * C

        for n in range(sumStep):
            f = (
                F
                + M @ (a0 * xn + a2 * vn + a3 * an)
                + C @ (a1 * xn + a4 * vn + a5 * an)
            )  # 等效力

            # next step results
            xnp = spsolve(K, f)
            # TODO: xnp shape is (l,) not (l,1)
            xnp = xnp.reshape(-1, 1)
            # attention: (l,) - (l,1) broadcasting to (l, l)
            anp = a0 * (xnp - xn) - a2 * vn - a3 * an
            vnp = vn + a6 * an + a7 * anp

            an = anp
            vn = vnp
            xn = xnp
            x[:, n] = xn.ravel()  # convert xn to 1d array

        return x
