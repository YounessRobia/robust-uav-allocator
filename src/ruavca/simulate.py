from dataclasses import dataclass
import numpy as np
from .quad_model import QuadParams, initial_state, plant_step
from .controllers import ControllerGains, outer_loop, full_attitude_torque, reduced_attitude_torque, trajectory_circle, trajectory_hover, trajectory_step, trajectory_lemniscate, trajectory_helix, trajectory_slalom
from .allocators import AllocatorConfig, allocate_inverse, allocate_qp
from .mpc_allocator import allocate_mpc
from .math_utils import rotation_angle_error


@dataclass
class Scenario:
    name: str
    duration: float = 8.0
    dt: float = 0.01
    trajectory: str = "circle"
    fault_time: float | None = None
    fault_motor: int = 1
    fault_level: float = 1.0
    fault_ramp_duration: float = 0.0
    fault_motor2: int | None = None
    fault_level2: float = 1.0
    gust_time: float | None = None
    gust_force: np.ndarray = None
    torque_disturbance: np.ndarray = None
    reduced_after_failure: bool = False
    landing_after_fault: bool = False
    landing_rate: float = 0.28
    ground_z: float = 0.05

    def __post_init__(self):
        if self.gust_force is None:
            self.gust_force = np.zeros(3)
        if self.torque_disturbance is None:
            self.torque_disturbance = np.zeros(3)


def get_ref(scn: Scenario, t: float):
    if scn.trajectory == "circle":
        ref = trajectory_circle(t)
    elif scn.trajectory == "step":
        ref = trajectory_step(t)
    elif scn.trajectory == "lemniscate":
        ref = trajectory_lemniscate(t)
    elif scn.trajectory == "helix":
        ref = trajectory_helix(t)
    elif scn.trajectory == "slalom":
        ref = trajectory_slalom(t)
    else:
        ref = trajectory_hover(t)

    if scn.landing_after_fault and scn.fault_time is not None and t >= scn.fault_time:
        p, v, a, yaw = ref
        z_start = float(p[2])
        t_rel = t - scn.fault_time
        z = max(scn.ground_z, z_start - scn.landing_rate * t_rel)
        vz = -scn.landing_rate if z > scn.ground_z + 1e-6 else 0.0
        p = np.array([0.0, 0.0, z])
        v = np.array([0.0, 0.0, vz])
        a = np.zeros(3)
        yaw = 0.0
        return p, v, a, yaw

    return ref


def true_rho(scn: Scenario, t: float):
    rho = np.ones(4)
    if scn.fault_time is None or t < scn.fault_time:
        return rho
    if scn.fault_ramp_duration > 0.0:
        alpha = min(1.0, (t - scn.fault_time) / scn.fault_ramp_duration)
        rho[scn.fault_motor] = 1.0 - alpha * (1.0 - scn.fault_level)
    else:
        rho[scn.fault_motor] = scn.fault_level
    if scn.fault_motor2 is not None:
        rho[scn.fault_motor2] = scn.fault_level2
    return rho


def gust(scn: Scenario, t: float):
    if scn.gust_time is not None and t >= scn.gust_time:
        # smooth gust onset
        amp = 1.0 - np.exp(-(t - scn.gust_time) / 0.25)
        return amp * scn.gust_force
    return np.zeros(3)


def simulate(allocator: str, scn: Scenario, seed: int = 4):
    rng = np.random.default_rng(seed)
    params = QuadParams()
    gains = ControllerGains()
    cfg = AllocatorConfig(f_min=params.f_min, f_max=params.f_max)
    B = params.B
    state = initial_state(params)
    u_prev = state["f_motor"].copy()
    rho_hat = np.ones(4)
    d_tau_hat = np.zeros(3)
    d_force_hat = np.zeros(3)

    N = int(scn.duration / scn.dt)
    log = {k: [] for k in [
        "t", "p", "v", "w", "R", "rho_true", "rho_hat", "u", "nu_d", "nu_actual", "nu_pred", "slack",
        "pos_err", "att_err", "sat_frac", "slew_frac", "yaw_rate", "yaw_weight"
    ]}

    for k in range(N):
        t = k * scn.dt
        ref = get_ref(scn, t)
        Fd, Rd, Tcmd = outer_loop(state, ref, params, gains, d_force_hat=d_force_hat)

        rho = true_rho(scn, t)
        # Lightweight observer proxy: noisy first-order convergence to true effectiveness.
        # This isolates the allocator demonstration from FDI algorithm complexity.
        fault_aware = allocator in ("robust", "mpc")
        if fault_aware:
            tau_rho = 0.35
            rho_hat += scn.dt * (rho - rho_hat) / tau_rho
            rho_hat += rng.normal(0.0, 0.001, size=4)
            rho_hat = np.clip(rho_hat, 0.0, 1.0)
        else:
            rho_hat = np.ones(4)

        severe_failure = scn.reduced_after_failure and (np.min(rho_hat) < 0.8)
        if fault_aware and scn.reduced_after_failure and severe_failure:
            tau_cmd, e_att = reduced_attitude_torque(state, Fd, params, gains, d_tau_hat=d_tau_hat)
        else:
            tau_cmd, e_att = full_attitude_torque(state, Rd, params, gains, d_tau_hat=d_tau_hat)

        # Clip desired virtual wrench to plausible controller outputs before allocation.
        nu_d = np.concatenate([[Tcmd], tau_cmd])
        nu_d[0] = np.clip(nu_d[0], 0.0, 4 * params.f_max)
        nu_d[1:] = np.clip(nu_d[1:], [-2.8, -2.8, -0.45], [2.8, 2.8, 0.45])

        if allocator == "inverse":
            u, info = allocate_inverse(B, nu_d, u_prev, cfg, scn.dt)
            predicted = B @ u
        elif allocator == "qp":
            u, info = allocate_qp(B, nu_d, u_prev, cfg, scn.dt, rho_hat=np.ones(4), fault_mode=False)
            predicted = info["achieved_pred"]
        elif allocator == "robust":
            fault_mode = np.min(rho_hat) < 0.75
            cfg.robust_margin_weight = 0.025 if fault_mode else 0.005
            u, info = allocate_qp(B, nu_d, u_prev, cfg, scn.dt, rho_hat=rho_hat, fault_mode=fault_mode)
            predicted = info["achieved_pred"]
        elif allocator == "mpc":
            fault_mode = np.min(rho_hat) < 0.75
            cfg.robust_margin_weight = 0.025 if fault_mode else 0.005
            u, info = allocate_mpc(
                B, nu_d, u_prev, state["f_motor"], cfg, scn.dt,
                rho_hat=rho_hat, fault_mode=fault_mode,
                horizon=8, motor_tau=params.motor_tau,
            )
            predicted = info["achieved_pred"]
        else:
            raise ValueError(f"unknown allocator {allocator}")

        f_dist = gust(scn, t)
        torque_dist = scn.torque_disturbance if (scn.gust_time is not None and t >= scn.gust_time) else np.zeros(3)
        state, actual_wrench = plant_step(state, u, rho, params, scn.dt, f_dist, torque_dist)
        u_prev = u.copy()

        p_d, _, _, _ = ref
        att_err = rotation_angle_error(state["R"], Rd)
        slack = nu_d - predicted
        log["t"].append(t)
        log["p"].append(state["p"].copy())
        log["v"].append(state["v"].copy())
        log["w"].append(state["w"].copy())
        log["R"].append(state["R"].copy())
        log["rho_true"].append(rho.copy())
        log["rho_hat"].append(rho_hat.copy())
        log["u"].append(u.copy())
        log["nu_d"].append(nu_d.copy())
        log["nu_actual"].append(actual_wrench.copy())
        log["nu_pred"].append(predicted.copy())
        log["slack"].append(slack.copy())
        log["pos_err"].append(np.linalg.norm(state["p"] - p_d))
        log["att_err"].append(att_err)
        log["sat_frac"].append(np.mean((u <= params.f_min + 1e-3) | (u >= params.f_max - 1e-3)))
        log["slew_frac"].append(np.mean(np.abs(u - u_prev) >= cfg.slew_rate * scn.dt - 1e-6))
        log["yaw_rate"].append(state["w"][2])
        log["yaw_weight"].append((cfg.weights_fault if allocator in ("robust", "mpc") and np.min(rho_hat) < 0.75 else cfg.weights_nominal)[3])

    for key in log:
        log[key] = np.asarray(log[key])
    return log


def metrics(log, start_time=0.0):
    mask = log["t"] >= start_time
    pos = log["pos_err"][mask]
    att = log["att_err"][mask]
    slack = log["slack"][mask]
    actual_err = (log["nu_d"][mask] - log["nu_actual"][mask])
    return {
        "pos_rmse_m": float(np.sqrt(np.mean(pos**2))),
        "pos_peak_m": float(np.max(pos)),
        "att_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(att**2)))),
        "allocator_reported_wrench_rmse": float(np.sqrt(np.mean(np.sum(slack**2, axis=1)))),
        "actual_wrench_rmse": float(np.sqrt(np.mean(np.sum(actual_err**2, axis=1)))),
        "thrust_slack_rmse_N": float(np.sqrt(np.mean(slack[:, 0]**2))),
        "actual_thrust_error_rmse_N": float(np.sqrt(np.mean(actual_err[:, 0]**2))),
        "yaw_slack_rmse_Nm": float(np.sqrt(np.mean(slack[:, 3]**2))),
        "actual_yaw_error_rmse_Nm": float(np.sqrt(np.mean(actual_err[:, 3]**2))),
        "sat_time_fraction": float(np.mean(log["sat_frac"][mask] > 0.0)),
        "max_abs_yaw_rate_rad_s": float(np.max(np.abs(log["yaw_rate"][mask]))),
    }
