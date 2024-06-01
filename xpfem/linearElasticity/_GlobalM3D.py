from xpfem import shapefunction


class GlobalM3D:
    def __init__(self, mnode):
        self.Dfun= shapefunction.Dfun(mnode)
        self.mnode = mnode
        
    def GM(self, region):
        pass