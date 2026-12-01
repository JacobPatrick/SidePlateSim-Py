import numpy as np
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FluidProperties:
    density: float
    viscosity: float


@dataclass(frozen=True)
class GearParams:
    inner_radius: float
    rotation_speed: float


@dataclass
class IterationParameters:
    initial_z: float
    initial_roll: float
    initial_pitch: float
    base_step_size: float
    max_step_size: float
    min_step_size: float
    total_time: float
    equilibrate_initial_state: bool = False
    equilibrium_max_evaluations: int = 50
    log_every_steps: int = 100
    log_path: str = "results/log/simulation.txt"


@dataclass(frozen=True)
class GearProfilePath:
    gear_poly_path: str
    relief_poly_path: str


@dataclass
class SidePlateState:
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0])
    )
    w: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class FilmParam:
    h_cells: np.ndarray
    h_grad: tuple[float, float]
    U_cells: np.ndarray
    ht_cells: np.ndarray
    bc_lst: list[float]
    # 可选的仿射速度梯度，U_grad[a, b] = dU_a/dx_b。
    # 未提供时，边界拖曳流使用所属单元的速度。
    U_grad: np.ndarray | None = None


@dataclass(frozen=True)
class FluidProp:
    mu: float


@dataclass
class Pressure:
    p: np.ndarray
    F: float
    center: np.ndarray


@dataclass(frozen=True)
class SidePlateMassProp:
    m: float
    Ic: np.ndarray
    barycenter: np.ndarray
    g_vec: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, -9.81])
    )


@dataclass
class ForceTorque:
    F: np.ndarray = field(default_factory=lambda: np.zeros(3))
    M: np.ndarray = field(default_factory=lambda: np.zeros(3))
