import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ruavca.quad_model import QuadParams
from ruavca.allocators import AllocatorConfig, allocate_qp
from ruavca.mpc_allocator import allocate_mpc


def test_qp_hover_allocation_close_to_hover():
    params = QuadParams()
    cfg = AllocatorConfig(f_min=params.f_min, f_max=params.f_max)
    nu = np.array([params.m * params.g, 0.0, 0.0, 0.0])
    u_prev = np.full(4, params.hover_motor_thrust)
    u, info = allocate_qp(params.B, nu, u_prev, cfg, dt=0.01)
    assert np.all(u >= params.f_min)
    assert np.all(u <= params.f_max)
    assert abs(np.sum(u) - params.m * params.g) < 0.2


def test_mpc_hover_allocation_close_to_hover():
    params = QuadParams()
    cfg = AllocatorConfig(f_min=params.f_min, f_max=params.f_max)
    nu = np.array([params.m * params.g, 0.0, 0.0, 0.0])
    u_prev = np.full(4, params.hover_motor_thrust)
    f_motor = np.full(4, params.hover_motor_thrust)
    u, info = allocate_mpc(
        params.B, nu, u_prev, f_motor, cfg, dt=0.01,
        rho_hat=np.ones(4), fault_mode=False, horizon=8,
        motor_tau=params.motor_tau,
    )
    assert np.all(u >= params.f_min)
    assert np.all(u <= params.f_max)
    assert abs(np.sum(u) - params.m * params.g) < 0.3
    assert info["status"].startswith("mpc")


def test_mpc_respects_first_step_slew_bound():
    params = QuadParams()
    cfg = AllocatorConfig(f_min=params.f_min, f_max=params.f_max, slew_rate=20.0)
    nu = np.array([4.0 * params.f_max, 0.0, 0.0, 0.0])  # impossibly large thrust
    u_prev = np.full(4, params.hover_motor_thrust)
    f_motor = np.full(4, params.hover_motor_thrust)
    dt = 0.01
    u, _ = allocate_mpc(
        params.B, nu, u_prev, f_motor, cfg, dt=dt,
        rho_hat=np.ones(4), fault_mode=False, horizon=8,
        motor_tau=params.motor_tau,
    )
    # The applied command must respect the per-step slew envelope.
    assert np.all(np.abs(u - u_prev) <= cfg.slew_rate * dt + 1e-6)
