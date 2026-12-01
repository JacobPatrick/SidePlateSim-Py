import numpy as np
from matplotlib import pyplot as plt
from matplotlib import tri as mtri
from matplotlib import cm, colors
from datetime import datetime
from pathlib import Path
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.collections import LineCollection
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union

from src.solver.mock_LPM import (
    DRIVE_GEAR_CENTER,
    SLAVE_GEAR_CENTER,
    GEAR_RADIUS,
    MockLPM,
)


def plot_shapely_poly(poly, fig_name, mode="save"):
    """绘制 Shapely 多边形对象"""
    if poly.is_empty:
        print("几何为空，请检查输入数据")
        return

    # 兼容 Polygon 与 MultiPolygon
    polygons = poly.geoms if poly.geom_type == "MultiPolygon" else [poly]

    _, ax = plt.subplots(figsize=(6, 6))
    for p in polygons:
        x, y = p.exterior.xy
        ax.plot(x, y, "b-", linewidth=1.5)

        for interior in p.interiors:
            xi, yi = interior.xy
            ax.plot(xi, yi, "r-", linewidth=1.5)

    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    plt.tight_layout()

    if mode == "save":
        plt.savefig(
            f'results/figures/{fig_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png',
            dpi=300,
        )
    elif mode == "show":
        plt.show()
    plt.close()


def plot_mesh(mesh, fig_name, mode="save"):
    """可视化 meshpy 生成的三角网格"""
    points = np.array(mesh.points)
    elements = np.array(mesh.elements)

    _, ax = plt.subplots(figsize=(6, 6))
    ax.triplot(points[:, 0], points[:, 1], elements, "b-", lw=0.5)
    ax.plot(
        points[:, 0],
        points[:, 1],
        "ro",
        markersize=3,
        alpha=0.5,
    )

    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    plt.tight_layout()
    if mode == "save":
        plt.savefig(
            f'results/figures/{fig_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png',
            dpi=300,
        )
    elif mode == "show":
        plt.show()
    plt.close()


def plot_pressure_distribution(
    mesh, p_cells, fig_name, contour="True", mode="save"
):
    points = np.array(mesh.points)
    elements = np.array(mesh.elements)
    centroids = np.mean(points[elements], axis=1)

    _, ax = plt.subplots(figsize=(6, 6))
    x = points[:, 0]
    y = points[:, 1]
    triang = mtri.Triangulation(x, y, triangles=elements)

    if contour == "Only":
        ax.triplot(x, y, elements, color="white", lw=0.5)

        cx = centroids[:, 0]
        cy = centroids[:, 1]
        cs = ax.tricontour(
            cx,
            cy,
            p_cells,
            levels=8,
            cmap="jet",
            linewidths=0.8,
        )
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.05)
        plt.colorbar(cs, cax=cax, label="Pressure [Pa]")

        for facet in mesh.facets:
            facet_points = np.array([mesh.points[i] for i in facet])
            ax.plot(
                facet_points[:, 0],
                facet_points[:, 1],
                color="black",
                lw=0.8,
            )
    else:
        c = ax.tripcolor(
            triang,
            facecolors=p_cells,
            cmap="jet",
            shading="flat",
        )
        c.set_clim(vmin=p_cells.min(), vmax=p_cells.max())  # 设置 colorbar 范围
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.05)
        plt.colorbar(c, cax=cax, label="Pressure [Pa]")

        if contour == "True":
            cx = centroids[:, 0]
            cy = centroids[:, 1]
            ax.tricontour(
                cx,
                cy,
                p_cells,
                levels=10,
                colors="black",
                linewidths=0.8,
                alpha=0.5,
            )

    ax.set_aspect("equal")
    if mode == "save":
        fig = ax.get_figure()
        fig.subplots_adjust(right=0.88)
        plt.savefig(
            f'results/figures/{fig_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png',
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )
    elif mode == "show":
        plt.show()
    plt.close()


def plot_gear_pressure_distribution(
    mesh1, p1, mesh2, p2, fig_name, contour="False", mode="save"
):
    points1 = np.array(mesh1.points)
    elements1 = np.array(mesh1.elements)
    centroids1 = np.mean(points1[elements1], axis=1)
    points2 = np.array(mesh2.points)
    elements2 = np.array(mesh2.elements)
    centroids2 = np.mean(points2[elements2], axis=1)

    pmin = min(p1.min(), p2.min())
    pmax = max(p1.max(), p2.max())

    # 合并两个 mesh
    n1 = len(points1)
    points = np.vstack([points1, points2])
    elements = np.vstack([elements1, elements2 + n1])
    centroids = np.vstack([centroids1, centroids2])
    p_cells = np.concatenate([p1, p2])

    _, ax = plt.subplots(figsize=(12, 6))
    x = points[:, 0]
    y = points[:, 1]
    triang = mtri.Triangulation(x, y, triangles=elements)

    if contour == "Only":
        ax.triplot(x, y, elements, color="white", lw=0.5)

        cx = centroids[:, 0]
        cy = centroids[:, 1]
        cs = ax.tricontour(
            cx,
            cy,
            p_cells,
            levels=8,
            cmap="jet",
            linewidths=0.8,
        )
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.05)
        plt.colorbar(cs, cax=cax, label="Pressure [Pa]")

        for facet in mesh1.facets:
            facet_points = np.array([mesh1.points[i] for i in facet])
            ax.plot(
                facet_points[:, 0],
                facet_points[:, 1],
                color="black",
                lw=0.8,
            )
        for facet in mesh2.facets:
            facet_points = np.array([mesh2.points[i] for i in facet])
            ax.plot(
                facet_points[:, 0],
                facet_points[:, 1],
                color="black",
                lw=0.8,
            )
    else:
        c = ax.tripcolor(
            triang,
            facecolors=p_cells,
            cmap="jet",
            shading="flat",
        )
        c.set_clim(vmin=p_cells.min(), vmax=p_cells.max())  # 设置 colorbar 范围
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.05)
        plt.colorbar(c, cax=cax, label="Pressure [Pa]")

        if contour == "True":
            cx = centroids[:, 0]
            cy = centroids[:, 1]
            ax.tricontour(
                cx,
                cy,
                p_cells,
                levels=10,
                colors="black",
                linewidths=0.8,
                alpha=0.5,
            )

        ax.set_aspect("equal")
        if mode == "save":
            fig = ax.get_figure()
            fig.subplots_adjust(right=0.88)
            plt.savefig(
                f'results/figures/{fig_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png',
                dpi=300,
                bbox_inches="tight",
                pad_inches=0.02,
            )
        elif mode == "show":
            plt.show()
        plt.close()


def _mesh_gear_polygon(mesh):
    """由网格的边界线段恢复齿轮轮廓（包括内孔）。"""
    points = np.asarray(mesh.points)
    edges = [LineString(points[facet]) for facet in mesh.facets]
    polygons = list(polygonize(edges))
    if not polygons:
        raise ValueError("mesh.facets 未构成闭合齿轮轮廓")
    # polygonize 也会单独返回内孔；网格三角形的重心只落在实体内。
    centroid = np.mean(points[np.asarray(mesh.elements)[0]], axis=0)
    gear = [poly for poly in polygons if poly.covers(Point(centroid))]
    if len(gear) != 1:
        raise ValueError("无法从 mesh.facets 确定齿轮轮廓")
    return gear[0]


def _cavity_pressure_regions(mesh1, pressures1, mesh2, pressures2):
    """按压力分界点计算齿腔，排除齿轮端面及其内孔。"""
    # 齿轮 Polygon 带有内孔；直接做差会把内孔重新算作齿腔。
    # 用外轮廓填满内孔后做差，端面和内孔均不会获得齿腔压力。
    gears = unary_union([
        Polygon(_mesh_gear_polygon(mesh).exterior)
        for mesh in (mesh1, mesh2)
    ])
    halves = (box(0, -1, 1, 1), box(-1, -1, 0, 1))
    regions = []
    for pressures, center, half in zip(
        (pressures1, pressures2),
        (DRIVE_GEAR_CENTER[:2], SLAVE_GEAR_CENTER[:2]),
        halves,
    ):
        markers = pressures[1:]  # 首项 p0 是内孔压力。
        if len(markers) < 2:
            raise ValueError("每个齿轮至少需要两个齿腔压力分界点")
        circle = Point(center).buffer(GEAR_RADIUS, quad_segs=128)
        cavity = circle.intersection(half).difference(gears)
        for i, (coord, pressure) in enumerate(markers):
            next_coord = markers[(i + 1) % len(markers)][0]
            sector = MockLPM._sector(center, coord, next_coord)
            area = cavity.intersection(sector)
            if not area.is_empty:
                regions.append((area, float(pressure)))
    return regions


def _add_pressure_polygon(ax, polygon, color, *, fill=True):
    """绘制带内孔的 Polygon 或 MultiPolygon。"""
    polygons = polygon.geoms if hasattr(polygon, "geoms") else (polygon,)
    for part in polygons:
        if part.is_empty:
            continue
        if part.geom_type != "Polygon":
            if hasattr(part, "geoms"):
                _add_pressure_polygon(ax, part, color, fill=fill)
            continue
        part = orient(part, sign=1.0)
        vertices, codes = [], []
        for ring in (part.exterior, *part.interiors):
            coords = np.asarray(ring.coords)
            vertices.extend(coords)
            codes.extend(
                [MplPath.MOVETO]
                + [MplPath.LINETO] * (len(coords) - 2)
                + [MplPath.CLOSEPOLY]
            )
        ax.add_patch(PathPatch(
            MplPath(vertices, codes),
            facecolor=color if fill else "none",
            edgecolor="black" if fill else color,
            linewidth=0.5 if fill else 0.8,
        ))


def _plot_cavity_pressure(mesh1, cavity_pressures1, mesh2, cavity_pressures2,
                          fig_name, contour, mode, film=None):
    regions = _cavity_pressure_regions(
        mesh1, cavity_pressures1, mesh2, cavity_pressures2
    )
    values = [pressure for _, pressure in regions]
    if film is not None:
        for p in film:
            values.extend(np.asarray(p, dtype=float).ravel().tolist())
    if not values:
        raise ValueError("没有可绘制的压力区域")
    norm = colors.Normalize(vmin=min(values), vmax=max(values))
    cmap = plt.get_cmap("jet")
    fig, ax = plt.subplots(figsize=(12, 6))
    for area, pressure in regions:
        color = cmap(norm(pressure))
        _add_pressure_polygon(ax, area, color, fill=contour != "Only")

    if film is not None:
        for mesh, p_cells in zip((mesh1, mesh2), film):
            points = np.asarray(mesh.points)
            elements = np.asarray(mesh.elements)
            p_cells = np.asarray(p_cells, dtype=float)
            if p_cells.shape != (len(elements),):
                raise ValueError("油膜压力必须与网格单元一一对应")
            if contour == "Only":
                centroids = np.mean(points[elements], axis=1)
                ax.tricontour(centroids[:, 0], centroids[:, 1], p_cells,
                              levels=8, cmap="jet", norm=norm, linewidths=0.8,
                              zorder=3)
            else:
                triang = mtri.Triangulation(points[:, 0], points[:, 1], elements)
                ax.tripcolor(triang, facecolors=p_cells, cmap="jet", norm=norm,
                             shading="flat", zorder=2)
                if contour == "True":
                    centroids = np.mean(points[elements], axis=1)
                    ax.tricontour(centroids[:, 0], centroids[:, 1], p_cells,
                                  levels=10, colors="black", linewidths=0.8,
                                  alpha=0.5, zorder=3)

        for mesh in (mesh1, mesh2):
            boundary = np.asarray(mesh.points)[np.asarray(mesh.facets, dtype=int)]
            ax.add_collection(LineCollection(
                boundary, colors="black", linewidths=0.9, zorder=10,
            ))

    scalar = cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.05)
    fig.colorbar(scalar, cax=cax, label="Pressure [Pa]")
    ax.set_aspect("equal")
    ax.autoscale_view()
    if mode == "save":
        fig.subplots_adjust(right=0.88)
        fig.savefig(
            f'results/figures/{fig_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png',
            dpi=300, bbox_inches="tight", pad_inches=0.02,
        )
    elif mode == "show":
        plt.show()
    plt.close(fig)


def plot_cavity_pressure_distribution(
    mesh1, cavity_pressures1, mesh2, cavity_pressures2,
    fig_name, contour="False", mode="save",
):
    """绘制齿腔压力分布；压力列表使用 MockLPM.solve() 的格式。"""
    _plot_cavity_pressure(mesh1, cavity_pressures1, mesh2, cavity_pressures2,
                          fig_name, contour, mode)


def plot_cavity_and_film_pressure_distribution(
    mesh1, p1, cavity_pressures1, mesh2, p2, cavity_pressures2,
    fig_name, contour="False", mode="save",
):
    """在同一色标上绘制齿腔压力与两个齿轮的端面油膜压力。"""
    _plot_cavity_pressure(mesh1, cavity_pressures1, mesh2, cavity_pressures2,
                          fig_name, contour, mode, film=(p1, p2))


def plot_film_thickness_distribution(
    mesh1, h1, mesh2, h2, fig_name, mode="save"
):
    points1 = np.array(mesh1.points)
    elements1 = np.array(mesh1.elements)
    points2 = np.array(mesh2.points)
    elements2 = np.array(mesh2.elements)

    # 转换为微米
    h1 = 1e6 * h1
    h2 = 1e6 * h2

    # 合并两个 mesh
    n1 = len(points1)
    points = np.vstack([points1, points2])
    elements = np.vstack([elements1, elements2 + n1])
    h = np.concatenate([h1, h2])

    # 绘图
    _, ax = plt.subplots(figsize=(12, 6))
    x = points[:, 0]
    y = points[:, 1]
    triang = mtri.Triangulation(x, y, triangles=elements)

    c = ax.tripcolor(
        triang,
        facecolors=h,
        cmap="jet",
        shading="flat",
    )

    # colorbar
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.05)
    plt.colorbar(c, cax=cax, label="Thickness [μm]")

    ax.set_aspect("equal")

    if mode == "save":
        fig = ax.get_figure()
        fig.subplots_adjust(right=0.88)
        plt.savefig(
            f'results/figures/{fig_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png',
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )
    elif mode == "show":
        plt.show()
    plt.close()


def plot_leak_rate(
    mesh,
    leak_rate,
    fig_name,
    mode="save",
    *,
    per_unit_length=True,
    output_dir="results/figures",
):
    """绘制每条 facet 的积分流量；默认除以边长，便于比较连续边界。

    leak_rate 应为 calc_leakage 默认返回的 m³/s 流量。
    per_unit_length=False 保留每条边的积分流量显示。
    output_dir 指定保存目录，默认仍为 results/figures。
    """
    facets = np.asarray(mesh.facets, dtype=int)
    leak_rate = np.asarray(leak_rate, dtype=float)
    if leak_rate.shape != (len(facets),):
        raise ValueError("leak_rate 必须与 mesh.facets 一一对应")
    if per_unit_length:
        points = np.asarray(mesh.points)
        lengths = np.linalg.norm(
            points[facets[:, 1]] - points[facets[:, 0]], axis=1
        )
        leak_rate = leak_rate / lengths
    fig, ax = plt.subplots(figsize=(6.5, 6))

    vmin = float(np.min(leak_rate))
    vmax = float(np.max(leak_rate))
    abs_max = max(abs(vmin), abs(vmax))
    vmin, vmax = (
        -abs_max,
        abs_max,
    )  # 设置对称的 colorbar 范围
    if vmin == vmax:
        vmax = vmin + 1.0
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("jet")

    for idx, facet_points in enumerate(facets):
        x = [mesh.points[j][0] for j in facet_points]
        y = [mesh.points[j][1] for j in facet_points]
        color = cmap(norm(leak_rate[idx]))
        ax.plot(x, y, color=color, linewidth=2)

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.05)
    label = (
        "Leak Rate per Length [m^2/s]"
        if per_unit_length
        else "Leak Rate [m^3/s]"
    )
    plt.colorbar(sm, cax=cax, label=label)
    if mode == "save":
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fig = ax.get_figure()
        fig.subplots_adjust(right=0.88)
        plt.savefig(
            output_dir
            / f'{fig_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png',
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )
    elif mode == "show":
        plt.show()
    plt.close()
