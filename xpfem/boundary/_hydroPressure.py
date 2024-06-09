import numpy as np


class hydroPressure:
    def __init__(self, edges, p0):
        self.edges = edges
        self.p0 = p0

    def transHydroPressure(self, meshP, boundaryP):
        pmat0 = np.zeros((meshP.points.shape[0], 1))
        for edge, p_init in zip(self.edges, self.p0):
            node_inlet = np.unique(
                boundaryP[boundaryP[:, 0] == edge, :][:, 1:]
            )  # nodes on inlet boundary
            pmat0[node_inlet] = p_init(meshP.points[node_inlet]).reshape(-1, 1)

        self.pmat0 = pmat0
