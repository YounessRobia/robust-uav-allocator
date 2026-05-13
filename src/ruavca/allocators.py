from dataclasses import dataclass
import numpy as np

try:
    from scipy.optimize import lsq_linear
except Exception:  # pragma: no cover
    lsq_linear = None


@dataclass
class AllocatorConfig:
    f_min: float
    f_max: float
    slew_rate: float = 80.0  # N/s for raw motor-thrust command
    effort_weight: float = 0.02
    slew_weight: float = 0.01
    robust_margin_weight: float = 0.0
    weights_nominal: np.ndarray = None
    weights_fault: np.ndarray = None

    def __post_init__(self):
        if self.weights_nominal is None:
            self.weights_nominal = np.array([8.0, 16.0, 16.0, 3.0])
        if self.weights_fault is None:
            # Thrust, roll, pitch dominate; yaw is the sacrificial axis.
            self.weights_fault = np.array([12.0, 24.0, 24.0, 0.15])


def allocate_inverse(B: np.ndarray, nu_d: np.ndarray, u_prev: np.ndarray, cfg: AllocatorConfig, dt: float):
    u = np.linalg.solve(B, nu_d)
    # Naive mixer: only hard motor clipping. No effectiveness adaptation, no priority logic.
    return np.clip(u, cfg.f_min, cfg.f_max), {"status": "inverse", "slack": nu_d - B @ np.clip(u, cfg.f_min, cfg.f_max)}


def allocate_qp(B: np.ndarray, nu_d: np.ndarray, u_prev: np.ndarray, cfg: AllocatorConfig, dt: float,
                rho_hat=None, fault_mode=False):
    if rho_hat is None:
        rho_hat = np.ones(B.shape[1])
    Be = B @ np.diag(rho_hat)
    W = cfg.weights_fault if fault_mode else cfg.weights_nominal
    u_trim = np.full(B.shape[1], 0.25 * max(nu_d[0], 0.0))
    u_trim = np.clip(u_trim, cfg.f_min, cfg.f_max)

    A = np.vstack([
        np.diag(W) @ Be,
        np.sqrt(cfg.effort_weight + cfg.robust_margin_weight) * np.eye(B.shape[1]),
        np.sqrt(cfg.slew_weight) * np.eye(B.shape[1]),
    ])
    b = np.concatenate([
        np.diag(W) @ nu_d,
        np.sqrt(cfg.effort_weight + cfg.robust_margin_weight) * u_trim,
        np.sqrt(cfg.slew_weight) * u_prev,
    ])

    du = cfg.slew_rate * dt
    lb = np.maximum(cfg.f_min * np.ones(B.shape[1]), u_prev - du)
    ub = np.minimum(cfg.f_max * np.ones(B.shape[1]), u_prev + du)

    if lsq_linear is not None:
        res = lsq_linear(A, b, bounds=(lb, ub), lsmr_tol="auto", max_iter=60)
        u = res.x
        status = "qp_optimal" if res.success else "qp_lsq_failed"
    else:
        # Fallback projected gradient for environments without SciPy.
        u = np.clip(u_prev.copy(), lb, ub)
        L = np.linalg.norm(A.T @ A, 2) + 1e-9
        alpha = 1.0 / L
        for _ in range(120):
            u -= alpha * (A.T @ (A @ u - b))
            u = np.clip(u, lb, ub)
        status = "qp_projected_gradient"

    achieved = Be @ u
    slack = nu_d - achieved
    saturated = np.logical_or(u <= cfg.f_min + 1e-4, u >= cfg.f_max - 1e-4)
    slew_limited = np.logical_or(np.isclose(u, lb, atol=1e-5), np.isclose(u, ub, atol=1e-5))
    return u, {
        "status": status,
        "achieved_pred": achieved,
        "slack": slack,
        "saturated": saturated,
        "slew_limited": slew_limited,
        "rho_hat": rho_hat.copy(),
        "weights": W.copy(),
    }
