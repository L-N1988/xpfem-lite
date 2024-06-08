class Field:
    def __init__(self, meshU, meshP, umat, vmat, pmat):
        self.meshU = meshU
        self.meshP = meshP
        # velocity field
        self.umat = umat
        self.vmat = vmat
        # pressure field
        self.pmat = pmat
