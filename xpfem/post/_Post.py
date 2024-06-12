import numpy as np
import pyvista as pv
import vtkmodules.all as vtk


def calculateSum(u):
    ndim = u.shape[1]
    if ndim == 2:
        usum = (u[:, 0] ** 2 + u[:, 1] ** 2) ** 0.5
    elif ndim == 3:
        usum = (u[:, 0] ** 2 + u[:, 1] ** 2 + u[:, 2] ** 2) ** 0.5
    return usum


def symMesh(mesh, sym):
    if not isinstance(sym, list):
        sym = [sym]
    for n in range(0, len(sym)):
        # REF: https://en.wikipedia.org/wiki/Normal_(geometry)#Normal_in_geometric_optics
        if sym[n] == "x":
            mesh += mesh.reflect((1, 0, 0), point=(0, 0, 0))
        elif sym[n] == "y":
            mesh += mesh.reflect((0, 1, 0), point=(0, 0, 0))
        elif sym[n] == "z":
            mesh += mesh.reflect((0, 0, 1), point=(0, 0, 0))

    return mesh


class Post:
    def __init__(self, ndim, mnode):
        self.ndim = ndim
        self.mnode = mnode

    def showScalar(self, region, scalar, name="scalar"):
        # 显示标量
        sumElem = region.mesh.sumElem
        node = region.mesh.points
        elem = region.mesh.cells
        celltypes = np.empty(sumElem, dtype=np.uint8)
        if self.ndim == 2:
            if self.mnode == 3:
                celltypes[:] = vtk.VTK_TRIANGLE
            elif self.mnode == 4:
                celltypes[:] = vtk.VTK_QUAD  # 4节点二维单元
            elif self.mnode == 6:
                celltypes[:] = vtk.VTK_QUADRATIC_TRIANGLE
            elif self.mnode == 8:
                celltypes[:] = vtk.VTK_QUADRATIC_QUAD  # 8节点二维单元
        else:
            celltypes[:] = vtk.VTK_HEXAHEDRON  # 8节点三维单元

        elemNew = elem[:, 0 : self.mnode]
        head = np.ones((elemNew.shape[0], 1), int) * elemNew.shape[1]

        dargs = dict(
            cmap="coolwarm",
            show_scalar_bar=True,
            scalar_bar_args={"title": name, "color": "k"},
        )
        if self.ndim == 2:
            node = np.concatenate((node, np.zeros((node.shape[0], 1), "float")), axis=1)
        mesh = pv.UnstructuredGrid(np.hstack((head, elemNew)), celltypes, node)

        pl = pv.Plotter()
        pl.add_mesh(mesh, scalars=scalar, **dargs, show_edges=True)
        pl.background_color = "white"
        pl.add_camera_orientation_widget()
        pl.add_text(
            "sumNode = "
            + str(region.mesh.sumNode)
            + "\n sumElem = "
            + str(region.mesh.sumElem),
            color="k",
        )
        pl.show()

    def showScalar_steps(
        self,
        region,
        scalar_mat,
        name,
        gifname="displacement.gif",
        clim=[0, 1],
        title=None,
    ):
        # 显示标量
        sumElem = region.mesh.sumElem
        node = region.mesh.points
        elem = region.mesh.cells
        celltypes = np.empty(sumElem, dtype=np.uint8)
        sumStep = scalar_mat.shape[1]

        if self.ndim == 2:
            if self.mnode == 3:
                celltypes[:] = vtk.VTK_TRIANGLE
            elif self.mnode == 4:
                celltypes[:] = vtk.VTK_QUAD  # 4节点二维单元
            elif self.mnode == 6:
                celltypes[:] = vtk.VTK_QUADRATIC_TRIANGLE
            elif self.mnode == 8:
                celltypes[:] = vtk.VTK_QUADRATIC_QUAD  # 8节点二维单元
        else:
            celltypes[:] = vtk.VTK_HEXAHEDRON  # 8节点三维单元

        elemNew = elem[:, 0 : self.mnode]
        head = np.ones((elemNew.shape[0], 1), int) * elemNew.shape[1]

        dargs = dict(
            cmap="coolwarm",
            show_scalar_bar=True,
            scalar_bar_args={"title": name, "color": "k"},
            clim=clim,
        )
        if self.ndim == 2:
            node = np.concatenate((node, np.zeros((node.shape[0], 1), "float")), axis=1)
        mesh = pv.UnstructuredGrid(np.hstack((head, elemNew)), celltypes, node)
        mesh.point_data["pressure"] = scalar_mat[:, 0]

        pl = pv.Plotter()
        pl.add_mesh(mesh, scalars="pressure", **dargs, show_edges=True)
        pl.background_color = "white"
        pl.add_camera_orientation_widget()
        if self.ndim == 2:
            pl.view_xy()

        # open GIF
        pl.open_gif(gifname)

        for step in range(1, sumStep):
            text_actor = pl.add_text(
                "Frame # " + str(step), position="lower_left", color="k"
            )
            mesh.point_data["pressure"] = scalar_mat[:, step - 1]
            # Write a frame. This triggers a render.
            pl.write_frame()
            pl.remove_actor(text_actor)

        # Closes and finalizes movie
        pl.close()

    def showDisplacement(
        self,
        region,
        displacement,
        direction="all",
        sym="none",
        show_deformed=False,
        scale=1.0,
        show_shade=False,
        opacity=0.2,
    ):
        # 显示位移，二维和三维
        sumElem = region.mesh.sumElem
        node = region.mesh.points
        elem = region.mesh.cells
        celltypes = np.empty(sumElem, dtype=np.uint8)
        if self.ndim == 2:
            if self.mnode == 3:
                celltypes[:] = vtk.VTK_TRIANGLE
            elif self.mnode == 4:
                celltypes[:] = vtk.VTK_QUAD  # 4节点二维单元
            elif self.mnode == 6:
                celltypes[:] = vtk.VTK_QUADRATIC_TRIANGLE
            elif self.mnode == 8:
                celltypes[:] = vtk.VTK_QUADRATIC_QUAD  # 8节点二维单元
        else:
            celltypes[:] = vtk.VTK_HEXAHEDRON  # 8节点三维单元

        elemNew = elem[:, 0 : self.mnode]
        if show_deformed:
            # for visual effect, the bigger scale, the more obvious displacement
            node_deformed = node + np.reshape(displacement, (-1, self.ndim)) * scale
            if self.ndim == 2:
                # set 2D nodes' all z direction to 0, use hstack() can get same result
                node_deformed = np.concatenate(
                    (node_deformed, np.zeros((node.shape[0], 1), "float")), axis=1
                )

        if self.ndim == 2:
            ux = displacement[0::2]
            uy = displacement[1::2]
        else:
            ux = displacement[0::3]
            uy = displacement[1::3]
            uz = displacement[2::3]
        head = (
            np.ones((elemNew.shape[0], 1), int) * elemNew.shape[1]
        )  # each element(or cell)'s node number
        if self.ndim == 2:
            # set 2D nodes' all z direction to 0, use hstack() can get same result
            node = np.concatenate((node, np.zeros((node.shape[0], 1), "float")), axis=1)

        if show_deformed:
            mesh = pv.UnstructuredGrid(
                np.hstack((head, elemNew)), celltypes, node_deformed
            )
        else:
            mesh = pv.UnstructuredGrid(np.hstack((head, elemNew)), celltypes, node)

        mesh.point_data["x"] = ux
        mesh.point_data["y"] = uy
        if self.ndim == 3:
            mesh.point_data["z"] = uz
        usum = calculateSum(np.reshape(displacement, (-1, self.ndim)))
        mesh.point_data["sum"] = usum

        mesh = symMesh(mesh, sym)

        dargs = dict(
            cmap="coolwarm",
            show_scalar_bar=True,
            scalar_bar_args={"title": direction, "color": "k"},
        )

        if direction == "all":
            dargs = dict(
                cmap="coolwarm",
                show_scalar_bar=False,
            )
            if self.ndim == 2:
                pl = pv.Plotter(shape=(1, 2))
                pl.subplot(0, 0)
                mesh.point_data.active_scalars_name = "x"
                pl.add_mesh(mesh.copy(), **dargs, show_edges=True)
                pl.add_text("X Displacement", color="k")
                pl.subplot(0, 1)
                mesh.point_data.active_scalars_name = "y"
                pl.add_mesh(mesh.copy(), **dargs, show_edges=True)
                pl.add_text("Y Displacement", color="k")
                pl.view_xy()
                pl.link_views()
            else:
                pl = pv.Plotter(shape=(1, 3))
                pl.subplot(0, 0)
                mesh.point_data.active_scalars_name = "x"
                pl.add_mesh(mesh.copy(), **dargs, show_edges=True)
                pl.add_text("X Displacement", color="k")
                pl.subplot(0, 1)
                mesh.point_data.active_scalars_name = "y"
                pl.add_mesh(mesh.copy(), **dargs, show_edges=True)
                pl.add_text("Y Displacement", color="k")
                pl.subplot(0, 2)
                mesh.point_data.active_scalars_name = "z"
                pl.add_mesh(mesh.copy(), **dargs, show_edges=True)
                pl.add_text("Z Displacement", color="k")
                pl.view_xy()
                pl.link_views()
        elif direction == "x":
            mesh.point_data.active_scalars_name = "x"
            pl = pv.Plotter()
            pl.add_mesh(mesh, **dargs, show_edges=True)
            pl.background_color = "white"
            pl.add_text("X Displacement", color="k")

        elif direction == "y":
            mesh.point_data.active_scalars_name = "y"
            pl = pv.Plotter()
            pl.add_mesh(mesh, **dargs, show_edges=True)
            pl.background_color = "white"
            pl.add_text("Y Displacement", color="k")

        elif direction == "z":
            mesh.point_data.active_scalars_name = "z"
            pl = pv.Plotter()
            pl.add_mesh(mesh, **dargs, show_edges=True)
            pl.background_color = "white"
            pl.add_text("Z Displacement", color="k")

        elif direction == "sum":
            mesh.point_data.active_scalars_name = "sum"
            pl = pv.Plotter()
            pl.add_mesh(mesh, **dargs, show_edges=True)
            pl.background_color = "white"
            pl.add_text("Total Displacement", color="k")

        if show_shade:
            mesh_undeformed = pv.UnstructuredGrid(
                np.hstack((head, elemNew)), celltypes, node
            )
            mesh_undeformed = symMesh(mesh_undeformed, sym)
            pl.add_mesh(mesh_undeformed, color="w", opacity=opacity)

        pl.background_color = "white"
        pl.add_camera_orientation_widget()
        if self.ndim == 2:
            pl.view_xy()
        pl.show()

    def showDisplacement_steps(
        self,
        region,
        displacement_mat,
        direction="all",
        sym="none",
        show_deformed=False,
        scale=1.0,
        show_shade=False,
        opacity=0.2,
        name="displacement.gif",
        clim=[0, 1],
        title=None,
    ):
        # 显示位移，二维和三维
        node = region.mesh.points
        elem = region.mesh.cells
        sumElem = region.mesh.sumElem
        sumNode = region.mesh.sumNode
        celltypes = np.empty(sumElem, dtype=np.uint8)
        sumStep = displacement_mat.shape[1]

        dargs = dict(
            cmap="coolwarm",
            show_scalar_bar=True,
            scalar_bar_args={"title": direction, "color": "k"},
            clim=clim,
        )

        if self.ndim == 2:
            # set 2D nodes' all z direction to 0
            node = np.concatenate((node, np.zeros((node.shape[0], 1), "float")), axis=1)
            if self.mnode == 3:
                celltypes[:] = vtk.VTK_TRIANGLE
            elif self.mnode == 4:
                celltypes[:] = vtk.VTK_QUAD  # 4节点二维单元
            elif self.mnode == 6:
                celltypes[:] = vtk.VTK_QUADRATIC_TRIANGLE
            elif self.mnode == 8:
                celltypes[:] = vtk.VTK_QUADRATIC_QUAD  # 8节点二维单元
        else:
            celltypes[:] = vtk.VTK_HEXAHEDRON  # 8节点三维单元

        head = (
            np.ones((sumElem, 1), int) * self.mnode
        )  # each element(or cell)'s node number
        # FIXME: not show deformed model yet
        mesh = pv.UnstructuredGrid(
            np.hstack((head, elem[:, 0 : self.mnode])), celltypes, node
        )

        # 初始零位移
        mesh.point_data["x"] = np.zeros((sumNode, 1))
        mesh.point_data["y"] = np.zeros((sumNode, 1))
        # TODO: check mesh.point_data has 'z' direction
        mesh.point_data["z"] = np.zeros(((sumNode, 1)))
        mesh.point_data["sum"] = np.zeros((sumNode, 1))

        if direction == "all":
            # FIXME: how to add colorbar to each subplot
            dargs = dict(
                cmap="coolwarm",
                show_scalar_bar=False,
            )
            if self.ndim == 2:
                pl = pv.Plotter(shape=(1, 2))
                pl.subplot(0, 0)
                mesh.point_data.active_scalars_name = "x"
                pl.add_mesh(mesh.copy(), **dargs, show_edges=True)
                pl.add_text("X Displacement", color="k")
                pl.subplot(0, 1)
                mesh.point_data.active_scalars_name = "y"
                pl.add_mesh(mesh.copy(), **dargs, show_edges=True)
                pl.add_text("Y Displacement", color="k")
                pl.view_xy()
                pl.link_views()
            else:
                pl = pv.Plotter(shape=(1, 3))
                pl.subplot(0, 0)
                mesh.point_data.active_scalars_name = "x"
                pl.add_mesh(mesh.copy(), **dargs, show_edges=True)
                pl.add_text("X Displacement", color="k")
                pl.subplot(0, 1)
                mesh.point_data.active_scalars_name = "y"
                pl.add_mesh(mesh.copy(), **dargs, show_edges=True)
                pl.add_text("Y Displacement", color="k")
                pl.subplot(0, 2)
                mesh.point_data.active_scalars_name = "z"
                pl.add_mesh(mesh.copy(), **dargs, show_edges=True)
                pl.add_text("Z Displacement", color="k")
                pl.view_xy()
                pl.link_views()
        elif direction == "x":
            mesh.point_data.active_scalars_name = "x"
            pl = pv.Plotter()
            pl.add_mesh(mesh, **dargs, show_edges=True)
            pl.background_color = "white"
            if title is None:
                pl.add_text("X Displacement", color="k")
            else:
                pl.add_text(title, color="k")

        elif direction == "y":
            mesh.point_data.active_scalars_name = "y"
            pl = pv.Plotter()
            pl.add_mesh(mesh, **dargs, show_edges=True)
            pl.background_color = "white"
            if title is None:
                pl.add_text("Y Displacement", color="k")
            else:
                pl.add_text(title, color="k")

        elif direction == "z":
            mesh.point_data.active_scalars_name = "z"
            pl = pv.Plotter()
            pl.add_mesh(mesh, **dargs, show_edges=True)
            pl.background_color = "white"
            pl.add_text("Z Displacement", color="k")

        elif direction == "sum":
            mesh.point_data.active_scalars_name = "sum"
            pl = pv.Plotter()
            pl.add_mesh(mesh, **dargs, show_edges=True)
            pl.background_color = "white"
            if title is None:
                pl.add_text("Total Displacement", color="k")
            else:
                pl.add_text(title, color="k")

        assert pl.mesh.points.shape[0] == sumNode
        # 检查返回的points坐标值是否与node编号所对应
        assert np.sum(np.concatenate(pl.mesh.points - node)) == 0

        # Open a gif
        pl.open_gif(name)

        for step in range(sumStep):
            text_actor = pl.add_text(
                "Frame # " + str(step), position="lower_left", color="k"
            )
            displacement = displacement_mat[:, step]
            displacement = np.reshape(displacement, (-1, self.ndim))

            if self.ndim == 2:
                # set 2D nodes' all z direction to 0, use hstack() can get same result
                displacement = np.concatenate(
                    (displacement, np.zeros((node.shape[0], 1), "float32")), axis=1
                )

            # ATTENTION: different data format in showDisplacement()
            ux = displacement[:, 0]
            uy = displacement[:, 1]
            uz = displacement[:, 2]

            # FIXME: 更改mesh变量的名称, mesh subclass is ambiguous with mesh variable
            # Update coordinates
            # FIXME: check pl.mesh.points vs mesh.points
            if show_deformed:
                mesh.points += displacement * scale
            else:
                pass

            # Update displacements
            mesh.point_data["x"] = ux
            mesh.point_data["y"] = uy
            # TODO: check mesh.point_data has 'z' direction
            mesh.point_data["z"] = uz

            usum = calculateSum(displacement)
            mesh.point_data["sum"] = usum

            pl.background_color = "white"
            pl.add_camera_orientation_widget()
            if self.ndim == 2:
                pl.view_xy()

            # Write a frame. This triggers a render.
            pl.write_frame()
            pl.remove_actor(text_actor)

        # Closes and finalizes movie
        pl.close()
