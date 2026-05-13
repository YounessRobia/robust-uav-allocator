"""
UAV Animator - produces 4-controller comparison GIFs for benchmark scenarios.

Layout (12x10 inches, 2x2 grid of 3D drone views):

    +-----------------+-----------------+
    |  Naive Inverse  |   Standard QP   |
    +-----------------+-----------------+
    |  Robust QP      |  Motor MPC      |
    +-----------------+-----------------+

3D rendering uses the logged R matrix (body->world rotation) to orient the
copter.  Motor health discs are Poly3DCollection in the body-XY plane,
colored by effectiveness.  Time-series diagnostics live in separate static
PNGs produced by run_benchmark.py.
"""
import sys
import io
import numpy as np

# The system mpl_toolkits (/usr/lib/python3/dist-packages) is incompatible with
# the user-installed matplotlib.  Evict it from sys.modules so Python
# re-discovers the correct version at the user-installed location.
for _k in list(sys.modules.keys()):
    if _k == "mpl_toolkits" or _k.startswith("mpl_toolkits."):
        del sys.modules[_k]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401  registers '3d' projection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

try:
    import imageio.v2 as imageio
except ImportError:
    try:
        import imageio
    except ImportError:
        imageio = None

_ARM = 0.25 / np.sqrt(2.0)

MOTOR_POS_BODY = np.array([
    [ _ARM,  _ARM, 0.0],
    [-_ARM,  _ARM, 0.0],
    [-_ARM, -_ARM, 0.0],
    [ _ARM, -_ARM, 0.0],
])

ARM_PAIRS = [(0, 2), (1, 3)]   # diagonal arm pairs
DISC_THETA = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
DISC_RADIUS = 0.038
TRAIL_STEPS = 200              # ~2 s at dt=0.01

ALLOCATOR_COLORS = {
    "inverse": "#e06c75",
    "qp":      "#61afef",
    "robust":  "#98c379",
    "mpc":     "#c678dd",
}
ALLOCATOR_LABELS = {
    "inverse": "Naive Inverse",
    "qp":      "Standard QP",
    "robust":  "Robust Fault-Tolerant QP",
    "mpc":     "Motor-level MPC",
}
ALLOCATOR_ORDER = ["inverse", "qp", "robust", "mpc"]

# 2x2 grid placement: (row, col) per allocator.
_GRID_POS = {
    "inverse": (0, 0),
    "qp":      (0, 1),
    "robust":  (1, 0),
    "mpc":     (1, 1),
}


def _motor_health_color(rho: float) -> str:
    if rho > 0.85:
        return "#2ecc71"
    elif rho > 0.50:
        return "#f39c12"
    return "#e74c3c"


def _motor_disc_verts(p_world, R, motor_idx, radius=DISC_RADIUS):
    """Return (N_theta, 3) disc vertices in world frame for one motor."""
    b1 = R[:, 0]
    b2 = R[:, 1]
    center = p_world + R @ MOTOR_POS_BODY[motor_idx]
    return (
        np.outer(np.cos(DISC_THETA), b1)
        + np.outer(np.sin(DISC_THETA), b2)
    ) * radius + center


def _draw_copter_3d(ax, p, R, rho, u, f_max=7.0):
    """Draw quadcopter body artists on a 3D axes for one frame."""
    for i, j in ARM_PAIRS:
        wi = p + R @ MOTOR_POS_BODY[i]
        wj = p + R @ MOTOR_POS_BODY[j]
        ax.plot(
            [wi[0], wj[0]], [wi[1], wj[1]], [wi[2], wj[2]],
            "k-", linewidth=2.5, zorder=5,
        )

    for m in range(4):
        scale = 0.7 + 0.6 * float(np.clip(u[m] / max(f_max, 1e-6), 0.0, 1.0))
        verts = _motor_disc_verts(p, R, m, radius=DISC_RADIUS * scale)
        poly = Poly3DCollection([verts], alpha=0.80, zorder=6)
        poly.set_facecolor(_motor_health_color(float(rho[m])))
        poly.set_edgecolor("k")
        poly.set_linewidth(0.5)
        ax.add_collection3d(poly)

    hd = R[:, 0] * 0.18
    ax.quiver(
        p[0], p[1], p[2],
        hd[0], hd[1], hd[2],
        color="navy", linewidth=1.5, arrow_length_ratio=0.4,
    )


def _render_3d_panel(ax, log, scn, p_ref, step, name, ax_limits):
    xlim, ylim, zlim = ax_limits
    p_arr = log["p"]
    R_arr = log["R"]
    rho   = log["rho_true"]
    u_arr = log["u"]
    pos_err = log["pos_err"]
    t_arr = log["t"]
    color = ALLOCATOR_COLORS[name]

    ax.plot(p_ref[:, 0], p_ref[:, 1], p_ref[:, 2],
            "--", color="gray", alpha=0.45, linewidth=1.0)

    t0 = max(0, step - TRAIL_STEPS)
    trail = p_arr[t0:step + 1]
    if len(trail) > 1:
        ax.plot(trail[:, 0], trail[:, 1], trail[:, 2],
                "-", color=color, linewidth=2.0, alpha=0.9)

    ax.scatter(*p_arr[step], s=40, color=color, zorder=10, depthshade=False)

    _draw_copter_3d(ax, p_arr[step], R_arr[step], rho[step], u_arr[step])

    if scn.gust_time is not None and t_arr[step] >= scn.gust_time:
        amp = 1.0 - np.exp(-(t_arr[step] - scn.gust_time) / 0.25)
        F = amp * scn.gust_force
        if np.linalg.norm(F) > 0.02:
            sc = 0.09
            ax.quiver(
                p_arr[step, 0], p_arr[step, 1], p_arr[step, 2],
                F[0] * sc, F[1] * sc, F[2] * sc,
                color="royalblue", linewidth=2.0, arrow_length_ratio=0.35,
            )

    fault_active = scn.fault_time is not None and t_arr[step] >= scn.fault_time
    fault_str = f"  FAULT M{scn.fault_motor}" if fault_active else ""
    ax.set_title(
        f"{ALLOCATOR_LABELS[name]}  |  ||e_p||={pos_err[step]:.3f} m{fault_str}",
        fontsize=10, color=color,
    )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_zlim(zlim)
    ax.set_xlabel("x [m]", fontsize=8, labelpad=1)
    ax.set_ylabel("y [m]", fontsize=8, labelpad=1)
    ax.set_zlabel("z [m]", fontsize=8, labelpad=1)
    ax.tick_params(labelsize=7)


class UAVAnimator:
    """Render a 2x2 4-controller comparison GIF for a benchmark scenario."""

    def __init__(self, fps: int = 20, dpi: int = 90):
        self.fps = fps
        self.dpi = dpi

    def _axis_limits(self, logs, p_ref, scn):
        all_p = [p_ref] + [log["p"] for log in logs.values()]
        all_p = np.vstack(all_p)
        pad = 0.40
        xlim = (all_p[:, 0].min() - pad, all_p[:, 0].max() + pad)
        ylim = (all_p[:, 1].min() - pad, all_p[:, 1].max() + pad)
        zlo  = min(getattr(scn, "ground_z", 0.0), all_p[:, 2].min()) - 0.15
        zhi  = all_p[:, 2].max() + 0.40
        return xlim, ylim, (zlo, zhi)

    def render(self, logs: dict, scn, gif_path) -> None:
        """Render and save the 2x2 comparison GIF.

        Parameters
        ----------
        logs : dict
            {"inverse": log, "qp": log, "robust": log, "mpc": log}
            from simulate().  Each log must contain keys
            p, R, rho_true, u, pos_err, t.
        scn : Scenario
        gif_path : str or Path
        """
        if imageio is None:
            print("[UAVAnimator] imageio not available - skipping GIF")
            return

        from pathlib import Path
        from ruavca.simulate import get_ref

        gif_path = Path(gif_path)
        gif_path.parent.mkdir(parents=True, exist_ok=True)

        # Pick a reference key that is guaranteed to be present.
        ref_key = next(iter(logs))
        t_arr = logs[ref_key]["t"]
        N     = len(t_arr)
        p_ref = np.array([get_ref(scn, float(t))[0] for t in t_arr])

        ax_limits = self._axis_limits(logs, p_ref, scn)
        stride    = max(1, int(round(1.0 / (self.fps * scn.dt))))
        steps     = list(range(0, N, stride))

        order_present = [name for name in ALLOCATOR_ORDER if name in logs]

        frames = []
        print(f"  Rendering {len(steps)} frames for '{scn.name}' ...")

        for i, step in enumerate(steps):
            fig = plt.figure(figsize=(12, 10))
            gs  = gridspec.GridSpec(
                2, 2, figure=fig,
                hspace=0.28, wspace=0.18,
                top=0.90, bottom=0.05,
                left=0.05, right=0.97,
            )

            for name in order_present:
                r, c = _GRID_POS[name]
                ax3d = fig.add_subplot(gs[r, c], projection="3d")
                _render_3d_panel(
                    ax3d, logs[name], scn,
                    p_ref, step, name, ax_limits,
                )

            fault_str = ""
            if scn.fault_time is not None and t_arr[step] >= scn.fault_time:
                fault_str = f"   |   motor {scn.fault_motor} fault active"
            fig.suptitle(
                f"{scn.name.replace('_', ' ').title()} - Controller Comparison"
                f"   (t = {t_arr[step]:.2f} s){fault_str}",
                fontsize=13, fontweight="bold",
            )

            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=self.dpi)
            plt.close(fig)
            buf.seek(0)
            frames.append(imageio.imread(buf))

            if (i + 1) % 20 == 0:
                print(f"    {i + 1}/{len(steps)} frames done")

        imageio.mimsave(str(gif_path), frames, fps=self.fps)
        print(f"  Saved -> {gif_path}  ({len(frames)} frames)")
