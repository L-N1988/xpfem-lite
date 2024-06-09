import numpy as np


class inlet:
    # u0, v0 are inlet velocities with respect to each boundary edge
    def __init__(self, edges, u0, v0):
        self.edges = edges
        self.u0 = u0
        self.v0 = v0

    def transVelocity(self, meshU, boundaryU):
        umat0 = np.zeros((meshU.points.shape[0], 1))
        vmat0 = np.zeros((meshU.points.shape[0], 1))
        for edge, u_inlet, v_inlet in zip(self.edges, self.u0, self.v0):
            node_inlet = np.unique(
                boundaryU[boundaryU[:, 0] == edge, :][:, 1:]
            )  # nodes on inlet boundary
            umat0[node_inlet] = u_inlet(meshU.points[node_inlet]).reshape(-1, 1)
            vmat0[node_inlet] = v_inlet(meshU.points[node_inlet]).reshape(-1, 1)

        self.umat0 = umat0
        self.vmat0 = vmat0
