from dataclasses import dataclass
import numpy as np
from .math_utils import so3_exp, orthonormalize


@dataclass
class QuadParams:
    m: float = 1.0
    g: float = 9.81
    l: float = 0.25
    yaw_moment_ratio: float = 0.016
    f_min: float = 0.0
    f_max: float = 7.0
    motor_tau: float = 0.045
    J: np.ndarray = None

    def __post_init__(self):
        if self.J is None:
            self.J = np.diag([0.012, 0.012, 0.021])

    @property
    def B(self) -> np.ndarray:
        # Motor order: front-right, rear-right, rear-left, front-left in an X configuration.
        a = self.l / np.sqrt(2.0)
        c = self.yaw_moment_ratio
        x = np.array([a, -a, -a, a])
        y = np.array([a, a, -a, -a])
        yaw_sign = np.array([1.0, -1.0, 1.0, -1.0])
        return np.vstack((
            np.ones(4),
            y,
            -x,
            c * yaw_sign,
        ))

    @property
    def hover_motor_thrust(self) -> float:
        return self.m * self.g / 4.0


def plant_step(state: dict, motor_cmd: np.ndarray, rho_true: np.ndarray,
               params: QuadParams, dt: float,
               force_dist_world: np.ndarray = None,
               torque_dist_body: np.ndarray = None) -> tuple[dict, np.ndarray]:
    if force_dist_world is None:
        force_dist_world = np.zeros(3)
    if torque_dist_body is None:
        torque_dist_body = np.zeros(3)

    p = state["p"].copy()
    v = state["v"].copy()
    R = state["R"].copy()
    w = state["w"].copy()
    f_motor = state["f_motor"].copy()

    # First-order actuator dynamics on raw motor thrust capability.
    f_motor = f_motor + dt * (motor_cmd - f_motor) / params.motor_tau
    f_motor = np.clip(f_motor, params.f_min, params.f_max)

    effective_f = rho_true * f_motor
    wrench = params.B @ effective_f
    T = wrench[0]
    tau = wrench[1:]

    e3 = np.array([0.0, 0.0, 1.0])
    acc = (R @ (T * e3)) / params.m - params.g * e3 + force_dist_world / params.m
    wdot = np.linalg.solve(params.J, tau + torque_dist_body - np.cross(w, params.J @ w))

    p = p + dt * v
    v = v + dt * acc
    R = R @ so3_exp(w * dt)
    # Numerical hygiene for long simulations.
    if state.get("step", 0) % 100 == 0:
        R = orthonormalize(R)
    w = w + dt * wdot

    new_state = {"p": p, "v": v, "R": R, "w": w, "f_motor": f_motor, "step": state.get("step", 0) + 1}
    return new_state, wrench


def initial_state(params: QuadParams, p0=None) -> dict:
    if p0 is None:
        p0 = np.array([0.0, 0.0, 1.0])
    return {
        "p": np.array(p0, dtype=float),
        "v": np.zeros(3),
        "R": np.eye(3),
        "w": np.zeros(3),
        "f_motor": np.full(4, params.hover_motor_thrust),
        "step": 0,
    }
