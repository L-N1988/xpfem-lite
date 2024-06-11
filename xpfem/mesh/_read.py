import numpy as np
from numpy import loadtxt

from ._mesh import Mesh


def readtxt(
    nodeFileName="NLIST.dat", elemFileName="ELIST.dat", dim=None, delimiter=None
):
    node = loadtxt(nodeFileName, delimiter=delimiter)
    elem = loadtxt(elemFileName, delimiter=delimiter)

    node = node[:, 1:]

    if dim is None:
        dim = node.shape[1]

    node = node[:, :dim]
    elem = elem[:, 2:]

    elem = elem - 1

    mesh = Mesh(node, elem)
    return mesh


# REF: https://gmsh.info/dev/doc/texinfo/gmsh.pdf#page=367
def readgmsh(nodeFileName, elemFileName, element_type, dim=None, delimiter=None):
    node = loadtxt(nodeFileName)

    with open(elemFileName, "r") as file:
        lines = file.readlines()

    elem = []
    for line in lines:
        row = list(map(float, line.split()))
        elem.append(row)

    # Pad shorter rows with zeros to convert to ndarray
    max_length = max(len(row) for row in elem)
    elem = np.array(
        [row + [0] * (max_length - len(row)) for row in elem], dtype="int64"
    )

    node = node[:, 1:]

    if dim is None:
        dim = node.shape[1]

    node = node[:, :dim]

    if element_type == 9:  # quadratic element for velocity field
        # element type 9: 6-node second order triangle (3 nodes associated with the vertices and 3 with the edges).
        # FIXME: hard code to retrive element node IDs
        inner_elem = elem[(elem[:, 1] == element_type), 5 : 5 + 6]
        inner_elem -= 1
        # element type 8: 3-node second order line (2 nodes associated with the vertices and 1 with the edge).
        # 3-node element format:
        # 0----2----1
        boundary = elem[elem[:, 1] == 8, 4 : 4 + 4]
        # the first column is tag for boundary edge group
        # boundary = boundary[:, [0, 1, 3, 2]]  # change node ID order FIXME: no need
        boundary[:, 1:] -= 1
        cell_type = "VTK_QUADRATIC_TRIANGLE"
        # # Organize boundary edges group by group
        # edge_group = set(boundary_tmp[:, 0])
        # for igroup in edge_group:
        #     # Filter all element nodes in same group
        #     iboundary = boundary_tmp[boundary_tmp[:, 0] == igroup, 1:]
        #     iboundary = iboundary.reshape(1, -1)
    elif element_type == 2:
        # element type 2: 3-node triangle
        inner_elem = elem[(elem[:, 1] == element_type), 5 : 5 + 3]
        inner_elem -= 1
        # element type 1: 2-node line
        # 2-node line format:
        # 0---------1
        boundary = elem[elem[:, 1] == 1, 4 : 4 + 3]
        boundary[:, 1:] -= 1
        cell_type = "VTK_TRIANGLE"
    else:
        pass

    mesh = Mesh(node, inner_elem, cell_type=cell_type)
    return mesh, boundary
