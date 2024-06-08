import numpy as np

from xpfem import shapefunction


class inlet:
    # u0, v0 are inlet velocities with respect to each boundary edge
    def __init__(self, edges, u0, v0):
        self.edges = edges
        self.u0 = u0
        self.v0 = v0

    def transVelocity(meshU, boundaryU, meshP, boundaryP):
        pass
