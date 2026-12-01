"""
模拟集中参数模型的输入输出
"""

import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from interface.types import Pressure

DRIVE_GEAR_CENTER = (0.0305, 0, 0)
SLAVE_GEAR_CENTER = (-0.0305, 0, 0)
GEAR_RADIUS = 0.035

LP = 0.0
MP = 1.9e6
HP = 4.9e6


class MockLPM:
    def __init__(self):
        pass

    def solve(self, t):
        """
        模拟LPM求解齿腔压力的过程，返回两个列表，分别表示主动轮和从动轮的压力分布
        """
        # return [0.0, ((0.0, -0.01), 0.0)], [0.0, ((0.0, -0.01), 0.0)]
        return [
            LP,
            ((DRIVE_GEAR_CENTER[0] + GEAR_RADIUS, DRIVE_GEAR_CENTER[1]), MP),
            ((DRIVE_GEAR_CENTER[0], DRIVE_GEAR_CENTER[1] - GEAR_RADIUS), HP),
            ((DRIVE_GEAR_CENTER[0] - GEAR_RADIUS, DRIVE_GEAR_CENTER[1]), LP),
        ], [
            LP,
            ((SLAVE_GEAR_CENTER[0] + GEAR_RADIUS, SLAVE_GEAR_CENTER[1]), HP),
            ((SLAVE_GEAR_CENTER[0], SLAVE_GEAR_CENTER[1] - GEAR_RADIUS), MP),
            ((SLAVE_GEAR_CENTER[0] - GEAR_RADIUS, SLAVE_GEAR_CENTER[1]), LP),
        ]

    @staticmethod
    def _sector(center, start, end):
        """从一个齿廓标记点顺时针走到下一个标记点。"""
        a0 = np.arctan2(start[1] - center[1], start[0] - center[0])
        a1 = np.arctan2(end[1] - center[1], end[0] - center[0])
        sweep = (a0 - a1) % (2 * np.pi)
        if np.isclose(sweep, 0):
            raise ValueError("齿腔标记点不能重合")
        angles = np.linspace(a0, a0 - sweep, max(3, int(sweep * 256) + 1))
        radius = 2 * GEAR_RADIUS
        return Polygon([center, *(
            (center[0] + radius * np.cos(a), center[1] + radius * np.sin(a))
            for a in angles
        )])

    def pressure_load(self, drive_pressures, slave_pressures,
                      drive_gear, slave_gear):
        """积分齿腔压力，返回 +z 合力与全局 xy 平面内的等效作用点。

        p0 是齿轮内孔压力，故不参与齿腔积分。中间的左右半平面
        分界对应两齿轮啮合处，避免连通的 HP/LP 区域重复计数。
        返回的 p 按主动轮、从动轮顺序存放各齿腔区域压力。
        """
        housing = unary_union([
            Point(center[:2]).buffer(GEAR_RADIUS, quad_segs=128)
            for center in (DRIVE_GEAR_CENTER, SLAVE_GEAR_CENTER)
        ])
        cavity = housing.difference(unary_union([drive_gear, slave_gear]))
        halves = (box(0, -1, 1, 1), box(-1, -1, 0, 1))
        total_force = 0.0
        first_moment = np.zeros(2)
        for pressures, center, half in zip(
            (drive_pressures, slave_pressures),
            (DRIVE_GEAR_CENTER[:2], SLAVE_GEAR_CENTER[:2]), halves,
        ):
            regions = pressures[1:]
            for i, (coord, pressure) in enumerate(regions):
                next_coord = regions[(i + 1) % len(regions)][0]
                area = cavity.intersection(half).intersection(
                    self._sector(center, coord, next_coord)
                )
                load = float(pressure) * area.area
                total_force += load
                if not area.is_empty:
                    first_moment += load * np.array(
                        [area.centroid.x, area.centroid.y]
                    )
        center = (
            first_moment / total_force
            if abs(total_force) >= 1e-12 else np.zeros(2)
        )
        return Pressure(
            p=np.asarray([
                float(pressure)
                for regions in (drive_pressures, slave_pressures)
                for _, pressure in regions[1:]
            ]),
            F=total_force,
            center=center,
        )
