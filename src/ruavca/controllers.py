from dataclasses import dataclass
import numpy as np
from .math_utils import vee, desired_attitude_from_force


@dataclass
class ControllerGains:
    Kp: np.ndarray = None
    Kv: np.ndarray = None
    KR: np.ndarray = None
    Kw: np.ndarray = None
    Kb: np.ndarray = None
    Kw_reduced: np.ndarray = None

    def __post_init__(self):
        if self.Kp is None:
            self.Kp = np.diag([2.5, 2.5, 4.0])
        if self.Kv is None:
            self.Kv = np.diag([2.2, 2.2, 3.0])
        if self.KR is None:
            self.KR = np.diag([3.0, 3.0, 0.35])
        if self.Kw is None:
            self.Kw = np.diag([0.22, 0.22, 0.08])
        if self.Kb is None:
            self.Kb = np.diag([3.2, 3.2, 0.0])
        if self.Kw_reduced is None:
            self.Kw_reduced = np.diag([0.24, 0.24, 0.0])


def trajectory_circle(t: float, radius=1.0, omega=0.45, z=1.2):
    p = np.array([radius * np.cos(omega * t), radius * np.sin(omega * t), z])
    v = np.array([-radius * omega * np.sin(omega * t), radius * omega * np.cos(omega * t), 0.0])
    a = np.array([-radius * omega**2 * np.cos(omega * t), -radius * omega**2 * np.sin(omega * t), 0.0])
    return p, v, a, 0.0


def trajectory_hover(t: float, z=1.2):
    return np.array([0.0, 0.0, z]), np.zeros(3), np.zeros(3), 0.0


def trajectory_step(t: float, z=1.2):
    # Smooth lateral position step after 1.5 s.
    target = 1.6 / (1.0 + np.exp(-2.5 * (t - 1.5)))
    # Analytic derivatives of sigmoid.
    s = target / 1.6
    ds = 2.5 * s * (1 - s)
    dds = 2.5 * ds * (1 - 2 * s)
    p = np.array([target, 0.0, z])
    v = np.array([1.6 * ds, 0.0, 0.0])
    a = np.array([1.6 * dds, 0.0, 0.0])
    return p, v, a, 0.0


def outer_loop(state: dict, ref: tuple, params, gains: ControllerGains, d_force_hat=None):
    if d_force_hat is None:
        d_force_hat = np.zeros(3)
    p_d, v_d, a_d, yaw_d = ref
    p = state["p"]
    v = state["v"]
    e3 = np.array([0.0, 0.0, 1.0])
    Fd = params.m * (a_d + gains.Kp @ (p_d - p) + gains.Kv @ (v_d - v) + params.g * e3) - d_force_hat
    Rd = desired_attitude_from_force(Fd, yaw_d)
    # command thrust along current body z to avoid unrealizable negative thrust when badly tilted
    T_cmd = float(np.dot(Fd, state["R"] @ e3))
    return Fd, Rd, T_cmd


def full_attitude_torque(state: dict, Rd: np.ndarray, params, gains: ControllerGains, d_tau_hat=None):
    if d_tau_hat is None:
        d_tau_hat = np.zeros(3)
    R = state["R"]
    w = state["w"]
    eR = 0.5 * vee(Rd.T @ R - R.T @ Rd)
    ew = w  # desired angular velocity zero for this benchmark
    tau = -gains.KR @ eR - gains.Kw @ ew + np.cross(w, params.J @ w) - d_tau_hat
    return tau, eR


def reduced_attitude_torque(state: dict, Fd_world: np.ndarray, params, gains: ControllerGains, d_tau_hat=None):
    if d_tau_hat is None:
        d_tau_hat = np.zeros(3)
    R = state["R"]
    w = state["w"]
    n = np.linalg.norm(Fd_world)
    if n < 1e-9:
        b3d = np.array([0.0, 0.0, 1.0])
    else:
        b3d = Fd_world / n
    b3 = R[:, 2]
    # Error in body coordinates; yaw component intentionally discarded.
    eb_body = R.T @ np.cross(b3d, b3)
    tau = -gains.Kb @ eb_body - gains.Kw_reduced @ w + np.cross(w, params.J @ w) - d_tau_hat
    tau[2] = 0.0
    return tau, eb_body


def trajectory_helix(t: float, radius=1.0, omega=0.6, climb_rate=0.15, z0=0.8):
    x  =  radius * np.cos(omega * t)
    y  =  radius * np.sin(omega * t)
    z  =  z0 + climb_rate * t
    vx = -radius * omega * np.sin(omega * t)
    vy =  radius * omega * np.cos(omega * t)
    ax_ = -radius * omega**2 * np.cos(omega * t)
    ay_ = -radius * omega**2 * np.sin(omega * t)
    return np.array([x, y, z]), np.array([vx, vy, climb_rate]), np.array([ax_, ay_, 0.0]), 0.0


def trajectory_slalom(t: float, amplitude=1.5, omega=0.8, z=1.2):
    x  =  amplitude * np.sin(omega * t)
    vx =  amplitude * omega * np.cos(omega * t)
    ax_ = -amplitude * omega**2 * np.sin(omega * t)
    return np.array([x, 0.0, z]), np.array([vx, 0.0, 0.0]), np.array([ax_, 0.0, 0.0]), 0.0


def trajectory_lemniscate(t: float, ax=1.3, ay=0.75, omega=0.85, z0=1.15, az=0.22, omega_z=0.42):
    """Dynamic figure-eight with vertical oscillation and yaw sweep."""
    x = ax * np.sin(omega * t)
    y = ay * np.sin(2.0 * omega * t)
    z = z0 + az * np.sin(omega_z * t + 0.3)

    vx = ax * omega * np.cos(omega * t)
    vy = 2.0 * ay * omega * np.cos(2.0 * omega * t)
    vz = az * omega_z * np.cos(omega_z * t + 0.3)

    axd = -ax * omega**2 * np.sin(omega * t)
    ayd = -4.0 * ay * omega**2 * np.sin(2.0 * omega * t)
    azd = -az * omega_z**2 * np.sin(omega_z * t + 0.3)

    yaw = 0.45 * np.sin(0.55 * t)
    return np.array([x, y, z]), np.array([vx, vy, vz]), np.array([axd, ayd, azd]), yaw
