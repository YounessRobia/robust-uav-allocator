"""
Motor-level Model Predictive Control allocator.

The MPC reuses the cost philosophy of `allocate_qp` (effectiveness-aware
weighted wrench tracking + effort + slew penalties) but solves it over a
short receding horizon while **predicting the first-order motor lag**:

    f_{k+1} = (1 - alpha) f_k + alpha u_k,    alpha = dt / motor_tau
    nu_k    = B diag(rho_hat) f_{k+1}

This anticipates spool-up delay so that, under fault or aggressive demands,
the optimizer can pre-emptively bias the motor command instead of only
reacting once the lagged thrust has drifted away from its target.

The QP is condensed into a single bounded least-squares problem and solved
by `scipy.optimize.lsq_linear` (the same dependency the rest of the package
already relies on).  Only `u_0` is applied; the remaining horizon serves as
a soft slew-rate regularizer.
"""
from __future__ import annotations

import numpy as np

try:
    from scipy.optimize import lsq_linear
except Exception:  # pragma: no cover - scipy is a hard dependency in pyproject
    lsq_linear = None

from .allocators import AllocatorConfig


def _build_prediction_matrices(alpha: float, horizon: int, n_motors: int = 4):
    """Pre-compute Phi (free response) and Gamma (forced response) matrices.

    State vector at stage k is f_k in R^{n_motors}; we predict f_1..f_N as
    F = Phi @ f_0 + Gamma @ U, with U = [u_0; ...; u_{N-1}].

    Phi has shape (N*n, n).  Gamma has shape (N*n, N*n) and is block lower
    triangular with blocks alpha * (1-alpha)^{i-j} * I_n.
    """
    n = n_motors
    N = horizon
    Phi = np.zeros((N * n, n))
    Gamma = np.zeros((N * n, N * n))
    one_minus = 1.0 - alpha
    I = np.eye(n)
    for i in range(N):
        Phi[i * n:(i + 1) * n, :] = (one_minus ** (i + 1)) * I
        for j in range(i + 1):
            Gamma[i * n:(i + 1) * n, j * n:(j + 1) * n] = (
                alpha * (one_minus ** (i - j))
            ) * I
    return Phi, Gamma


def allocate_mpc(
    B: np.ndarray,
    nu_d: np.ndarray,
    u_prev: np.ndarray,
    f_motor: np.ndarray,
    cfg: AllocatorConfig,
    dt: float,
    rho_hat: np.ndarray | None = None,
    fault_mode: bool = False,
    horizon: int = 8,
    motor_tau: float = 0.045,
):
    """Solve the motor-level MPC and return the first applied command.

    Parameters
    ----------
    B : (4, 4) np.ndarray
        Control effectiveness matrix mapping motor thrusts -> wrench.
    nu_d : (4,) np.ndarray
        Desired virtual wrench [T, tau_x, tau_y, tau_z].
    u_prev : (4,) np.ndarray
        Previously applied motor command (used for slew penalty / bound).
    f_motor : (4,) np.ndarray
        Current actual motor-thrust state f_0 (from plant).
    cfg : AllocatorConfig
        Shared allocator configuration (bounds, weights, penalties).
    dt : float
        Simulation step (also the MPC discretization step).
    rho_hat : (4,) np.ndarray or None
        Estimated motor effectiveness; defaults to ones.
    fault_mode : bool
        Whether to switch to the fault weighting profile (yaw relaxed).
    horizon : int
        Number of prediction stages N.  Default 8.
    motor_tau : float
        Motor first-order time constant used to build the prediction model.

    Returns
    -------
    u : (4,) np.ndarray
        Applied motor command (u_0 from the MPC plan).
    info : dict
        Diagnostic dictionary matching the `allocate_qp` contract.
    """
    n = B.shape[1]
    if rho_hat is None:
        rho_hat = np.ones(n)

    alpha = float(np.clip(dt / max(motor_tau, 1e-6), 0.0, 1.0))
    Phi, Gamma = _build_prediction_matrices(alpha, horizon, n)

    M = B @ np.diag(rho_hat)                 # wrench per motor thrust
    W = cfg.weights_fault if fault_mode else cfg.weights_nominal
    Wmat = np.diag(W)
    WM = Wmat @ M                            # (4, n)

    N = horizon
    nv = 4                                   # wrench dimension

    # Block-diagonal stack of WM for the wrench tracking residual.
    WM_block = np.zeros((N * nv, N * n))
    for k in range(N):
        WM_block[k * nv:(k + 1) * nv, :] = WM @ Gamma[k * n:(k + 1) * n, :]
    # Free response contribution to be subtracted from the wrench target.
    free_wrench = np.zeros(N * nv)
    for k in range(N):
        free_wrench[k * nv:(k + 1) * nv] = WM @ Phi[k * n:(k + 1) * n, :] @ f_motor

    # Stacked target Wmat @ nu_d on every stage.
    b_track = np.tile(Wmat @ nu_d, N) - free_wrench

    # Effort regularizer ||sqrt(lambda_u) (u_k - u_trim)|| stacked over k.
    u_trim_scalar = 0.25 * max(nu_d[0], 0.0)
    u_trim = np.clip(np.full(n, u_trim_scalar), cfg.f_min, cfg.f_max)
    eff_w = np.sqrt(cfg.effort_weight + cfg.robust_margin_weight)
    A_eff = eff_w * np.eye(N * n)
    b_eff = eff_w * np.tile(u_trim, N)

    # Slew regularizer ||sqrt(lambda_du) (u_k - u_{k-1})|| with u_{-1} = u_prev.
    slew_w = np.sqrt(cfg.slew_weight)
    A_slew = np.zeros((N * n, N * n))
    b_slew = np.zeros(N * n)
    I_n = np.eye(n)
    for k in range(N):
        A_slew[k * n:(k + 1) * n, k * n:(k + 1) * n] = slew_w * I_n
        if k == 0:
            b_slew[k * n:(k + 1) * n] = slew_w * u_prev
        else:
            A_slew[k * n:(k + 1) * n, (k - 1) * n:k * n] = -slew_w * I_n

    A_big = np.vstack([WM_block, A_eff, A_slew])
    b_big = np.concatenate([b_track, b_eff, b_slew])

    # Bounds.  All horizon steps live inside the global motor envelope, and
    # the *applied* step u_0 also obeys the hard slew limit relative to u_prev.
    du = cfg.slew_rate * dt
    lb = np.full(N * n, cfg.f_min)
    ub = np.full(N * n, cfg.f_max)
    lb[:n] = np.maximum(cfg.f_min, u_prev - du)
    ub[:n] = np.minimum(cfg.f_max, u_prev + du)

    if lsq_linear is not None:
        res = lsq_linear(A_big, b_big, bounds=(lb, ub), lsmr_tol="auto", max_iter=80)
        U = res.x
        status = "mpc_optimal" if res.success else "mpc_lsq_failed"
    else:
        # Projected-gradient fallback (no scipy).  Matches the qp allocator style.
        U = np.clip(np.tile(u_prev, N), lb, ub)
        L = np.linalg.norm(A_big.T @ A_big, 2) + 1e-9
        step = 1.0 / L
        for _ in range(150):
            U -= step * (A_big.T @ (A_big @ U - b_big))
            U = np.clip(U, lb, ub)
        status = "mpc_projected_gradient"

    u = U[:n].copy()

    # Diagnostics: the *predicted* wrench delivered at the next sample
    # (post motor lag) under the planned u_0.  This matches the existing
    # allocate_qp 'achieved_pred' convention more closely than a static
    # B @ u would, since it accounts for the lag the QP cannot see.
    f1 = (1.0 - alpha) * f_motor + alpha * u
    achieved_pred = M @ f1
    slack = nu_d - achieved_pred

    # Full horizon wrench prediction for downstream diagnostics.
    F_pred = Phi @ f_motor + Gamma @ U
    horizon_pred_wrench = (M @ F_pred.reshape(N, n).T).T  # shape (N, nv)

    saturated = np.logical_or(u <= cfg.f_min + 1e-4, u >= cfg.f_max - 1e-4)
    slew_limited = np.logical_or(
        np.isclose(u, lb[:n], atol=1e-5),
        np.isclose(u, ub[:n], atol=1e-5),
    )

    return u, {
        "status": status,
        "achieved_pred": achieved_pred,
        "slack": slack,
        "saturated": saturated,
        "slew_limited": slew_limited,
        "rho_hat": rho_hat.copy(),
        "weights": W.copy(),
        "horizon_pred_wrench": horizon_pred_wrench,
        "horizon_plan": U.reshape(N, n),
    }
