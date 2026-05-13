import io
import json
import sys
from pathlib import Path

# Make the example runnable from a fresh clone without installation.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import matplotlib.pyplot as plt
import numpy as np

from ruavca.simulate import Scenario, simulate, metrics

try:
    import imageio.v2 as imageio
except Exception:  # pragma: no cover
    imageio = None


def _reference_samples(scn, t):
    t = np.asarray(t)
    if scn.trajectory == 'circle':
        radius = 1.0
        omega = 0.45
        z = 1.2
        p = np.column_stack([radius * np.cos(omega * t), radius * np.sin(omega * t), np.full_like(t, z)])
    elif scn.trajectory == 'step':
        target = 1.6 / (1.0 + np.exp(-2.5 * (t - 1.5)))
        p = np.column_stack([target, np.zeros_like(t), np.full_like(t, 1.2)])
    elif scn.trajectory == 'lemniscate':
        ax = 1.3
        ay = 0.75
        omega = 0.85
        z0 = 1.15
        az = 0.22
        omega_z = 0.42
        p = np.column_stack([
            ax * np.sin(omega * t),
            ay * np.sin(2.0 * omega * t),
            z0 + az * np.sin(omega_z * t + 0.3),
        ])
    else:
        p = np.column_stack([np.zeros_like(t), np.zeros_like(t), np.full_like(t, 1.2)])

    if scn.landing_after_fault and scn.fault_time is not None:
        mask = t >= scn.fault_time
        if np.any(mask):
            z_start = p[mask][0, 2]
            z = np.maximum(scn.ground_z, z_start - scn.landing_rate * (t[mask] - scn.fault_time))
            p[mask, 0] = 0.0
            p[mask, 1] = 0.0
            p[mask, 2] = z
    return p


def plot_case(logs, outdir, scenario_name, scn=None):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    names = list(logs.keys())

    plt.figure(figsize=(8, 4.5))
    for name in names:
        log = logs[name]
        plt.plot(log['t'], log['pos_err'], label=name)
    plt.xlabel('time [s]')
    plt.ylabel('position error [m]')
    plt.title(f'{scenario_name}: tracking error')
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f'{scenario_name}_position_error.png', dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    for name in names:
        log = logs[name]
        plt.plot(log['t'], log['slack'][:, 0], label=f'{name}: thrust slack')
    plt.xlabel('time [s]')
    plt.ylabel('T_d - T_pred [N]')
    plt.title(f'{scenario_name}: thrust infeasibility reported by allocator')
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f'{scenario_name}_thrust_slack.png', dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    for name in names:
        log = logs[name]
        plt.plot(log['t'], log['slack'][:, 3], label=f'{name}: yaw slack')
    plt.xlabel('time [s]')
    plt.ylabel('τz,d - τz,pred [N m]')
    plt.title(f'{scenario_name}: yaw torque sacrifice')
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f'{scenario_name}_yaw_slack.png', dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    for name in names:
        log = logs[name]
        plt.plot(log['t'], log['u'][:, 1], label=f'{name}: motor 2 command')
    plt.xlabel('time [s]')
    plt.ylabel('raw motor thrust command [N]')
    plt.title(f'{scenario_name}: command to degraded motor')
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f'{scenario_name}_degraded_motor_command.png', dpi=160)
    plt.close()

    if 'robust' in logs:
        log = logs['robust']
        plt.figure(figsize=(8, 4.5))
        plt.plot(log['t'], log['rho_true'][:, 1], label='true motor 2 effectiveness')
        plt.plot(log['t'], log['rho_hat'][:, 1], label='estimated motor 2 effectiveness')
        plt.xlabel('time [s]')
        plt.ylabel('ρ₂')
        plt.title(f'{scenario_name}: effectiveness observer proxy')
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f'{scenario_name}_effectiveness.png', dpi=160)
        plt.close()

    if scn is not None and scn.trajectory in {'circle', 'step', 'lemniscate', 'hover'}:
        tref = np.asarray(logs[names[0]]['t'])
        pref = _reference_samples(scn, tref)

        plt.figure(figsize=(6.2, 5.2))
        plt.plot(pref[:, 0], pref[:, 1], label='reference')
        for name in names:
            p = logs[name]['p']
            plt.plot(p[:, 0], p[:, 1], label=name)
        plt.xlabel('x [m]')
        plt.ylabel('y [m]')
        plt.title(f'{scenario_name}: horizontal trajectory tracking')
        plt.legend()
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(outdir / f'{scenario_name}_xy_tracking.png', dpi=160)
        plt.close()

        plt.figure(figsize=(8, 4.5))
        plt.plot(tref, pref[:, 2], label='reference z')
        for name in names:
            plt.plot(logs[name]['t'], logs[name]['p'][:, 2], label=f'{name}: z')
        if scn.fault_time is not None:
            plt.axvline(scn.fault_time, linestyle='--', linewidth=1.0, label='fault time')
        plt.xlabel('time [s]')
        plt.ylabel('z [m]')
        plt.title(f'{scenario_name}: vertical trajectory tracking')
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f'{scenario_name}_z_tracking.png', dpi=160)
        plt.close()


def create_landing_gif(log, scn, gif_path):
    if imageio is None:
        print('imageio not installed; skipping GIF')
        return
    gif_path = Path(gif_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)

    t = log['t']
    p = log['p']
    pref = _reference_samples(scn, t)
    ground_z = scn.ground_z
    xlim = (min(np.min(p[:, 0]), np.min(pref[:, 0])) - 0.6, max(np.max(p[:, 0]), np.max(pref[:, 0])) + 0.6)
    zlim = (min(np.min(p[:, 2]), ground_z) - 0.1, max(np.max(p[:, 2]), np.max(pref[:, 2])) + 0.2)
    frames = []
    stride = max(1, len(t) // 50)
    for idx in range(0, len(t), stride):
        fig = plt.figure(figsize=(8.5, 4.8))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.1])
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])

        ax1.plot(pref[:, 0], pref[:, 2], label='reference', linewidth=1.5)
        ax1.plot(p[:idx + 1, 0], p[:idx + 1, 2], label='robust actual', linewidth=1.8)
        ax1.scatter([p[idx, 0]], [p[idx, 2]], s=40)
        ax1.axhline(ground_z, linestyle='--', linewidth=1.0, label='ground')
        if scn.fault_time is not None:
            fault_idx = min(np.searchsorted(t, scn.fault_time), len(t) - 1)
            ax1.scatter([pref[fault_idx, 0]], [pref[fault_idx, 2]], s=30, marker='x', label='fault trigger')
        ax1.set_xlabel('x [m]')
        ax1.set_ylabel('z [m]')
        ax1.set_xlim(xlim)
        ax1.set_ylim(zlim)
        ax1.set_title('Failsafe landing trajectory')
        ax1.legend(loc='best', fontsize=8)

        ax2.plot(t, pref[:, 2], label='reference z', linewidth=1.5)
        ax2.plot(t[:idx + 1], p[:idx + 1, 2], label='actual z', linewidth=1.8)
        ax2.scatter([t[idx]], [p[idx, 2]], s=40)
        if scn.fault_time is not None:
            ax2.axvline(scn.fault_time, linestyle='--', linewidth=1.0, label='fault time')
        ax2.axhline(ground_z, linestyle='--', linewidth=1.0, label='ground')
        ax2.set_xlabel('time [s]')
        ax2.set_ylabel('z [m]')
        ax2.set_xlim(t[0], t[-1])
        ax2.set_ylim(zlim)
        ax2.set_title(f't = {t[idx]:.2f} s')
        ax2.legend(loc='best', fontsize=8)

        fig.suptitle('Robust allocator failsafe landing after motor fault')
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100)
        plt.close(fig)
        buf.seek(0)
        frames.append(imageio.imread(buf))

    imageio.mimsave(gif_path, frames, duration=0.10)


CONTROLLER_COLORS = {
    'inverse': '#e06c75',
    'qp':      '#61afef',
    'robust':  '#98c379',
    'mpc':     '#c678dd',
}
CONTROLLER_LABELS = {
    'inverse': 'Naive Inverse',
    'qp':      'Standard QP',
    'robust':  'Robust QP',
    'mpc':     'Motor-level MPC',
}

# Navigation / control metrics displayed in the per-scenario bar dashboard.
BAR_METRIC_SPECS = [
    ('pos_rmse_m',            'position RMSE',          '[m]'),
    ('pos_peak_m',            'peak position error',    '[m]'),
    ('att_rmse_deg',          'attitude RMSE',          '[deg]'),
    ('thrust_slack_rmse_N',   'thrust slack RMSE',      '[N]'),
    ('yaw_slack_rmse_Nm',     'yaw slack RMSE',         '[N\u00b7m]'),
    ('sat_time_fraction',     'saturation time frac.',  '[-]'),
]


def plot_metric_bars(scenario_metrics: dict, scenario_name: str, outdir: Path):
    """Grouped bar chart per scenario: each metric across all controllers.

    `scenario_metrics` has shape {controller: {metric_key: value}}.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    controllers = [c for c in CONTROLLER_LABELS.keys() if c in scenario_metrics]
    if not controllers:
        return
    n_ctrl = len(controllers)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    fig.suptitle(
        f'{scenario_name}: navigation / control metrics',
        fontsize=13, fontweight='bold',
    )
    axes = axes.ravel()
    x = np.arange(n_ctrl)
    for ax, (key, title, unit) in zip(axes, BAR_METRIC_SPECS):
        values = [scenario_metrics[c].get(key, np.nan) for c in controllers]
        colors = [CONTROLLER_COLORS[c] for c in controllers]
        bars = ax.bar(x, values, color=colors, edgecolor='black', linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([CONTROLLER_LABELS[c] for c in controllers],
                           rotation=20, ha='right', fontsize=8)
        ax.set_title(f'{title} {unit}', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        ymax = max(values) if any(np.isfinite(values)) else 1.0
        ax.set_ylim(0.0, max(1e-9, ymax * 1.25))
        for bar, v in zip(bars, values):
            if np.isfinite(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height(),
                    f'{v:.3g}',
                    ha='center', va='bottom', fontsize=7.5,
                )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(outdir / f'{scenario_name}_controller_metrics.png', dpi=160)
    plt.close(fig)


def plot_aggregate_metrics(all_metrics: dict, outdir: Path):
    """Cross-scenario summary: one bar chart per metric, grouped by scenario."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    scenarios = list(all_metrics.keys())
    controllers = list(CONTROLLER_LABELS.keys())
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle('Cross-scenario controller comparison', fontsize=13, fontweight='bold')
    axes = axes.ravel()
    n_scn = len(scenarios)
    n_ctrl = len(controllers)
    bar_width = 0.8 / n_ctrl
    x = np.arange(n_scn)
    for ax, (key, title, unit) in zip(axes, BAR_METRIC_SPECS):
        for i, c in enumerate(controllers):
            vals = [all_metrics[s].get(c, {}).get(key, np.nan) for s in scenarios]
            ax.bar(
                x + (i - (n_ctrl - 1) / 2) * bar_width,
                vals,
                width=bar_width,
                color=CONTROLLER_COLORS[c],
                edgecolor='black',
                linewidth=0.4,
                label=CONTROLLER_LABELS[c],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=18, ha='right', fontsize=8)
        ax.set_title(f'{title} {unit}', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
    axes[0].legend(fontsize=8, loc='upper left', framealpha=0.85)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(outdir / 'cross_scenario_controller_metrics.png', dpi=160)
    plt.close(fig)


def scenario_list():
    return [
        Scenario(name='nominal_circle', duration=8.0, trajectory='circle'),
        Scenario(name='partial_fault_gust', duration=8.0, trajectory='step', fault_time=2.5, fault_motor=1,
                 fault_level=0.55, gust_time=3.0, gust_force=np.array([1.2, -0.4, 0.0]),
                 torque_disturbance=np.array([0.02, -0.015, 0.0])),
        Scenario(name='complete_failure', duration=7.0, trajectory='hover', fault_time=2.0, fault_motor=1,
                 fault_level=0.0, gust_time=2.2, gust_force=np.array([0.4, 0.0, 0.0]),
                 reduced_after_failure=True),
        Scenario(name='dynamic_lemniscate_fault', duration=10.0, trajectory='lemniscate', fault_time=3.0, fault_motor=1,
                 fault_level=0.6, gust_time=4.2, gust_force=np.array([1.1, -0.8, 0.15]),
                 torque_disturbance=np.array([0.03, -0.02, 0.0])),
        Scenario(name='failsafe_landing_fault', duration=8.5, trajectory='hover', fault_time=2.4, fault_motor=1,
                 fault_level=0.55, gust_time=2.8, gust_force=np.array([0.25, -0.08, 0.0]),
                 torque_disturbance=np.array([0.01, -0.01, 0.0]), reduced_after_failure=True,
                 landing_after_fault=True, landing_rate=0.22, ground_z=0.05),
    ]


def main():
    outdir = ROOT / 'results' / 'figures'
    gif_outdir = ROOT / 'results' / 'gifs'
    metrics_out = ROOT / 'results' / 'metrics.json'
    allocators = ['inverse', 'qp', 'robust', 'mpc']
    all_metrics = {}
    for scn in scenario_list():
        print(f"[run_benchmark] scenario: {scn.name}")
        logs = {}
        for name in allocators:
            print(f"  simulating [{name}] ...")
            logs[name] = simulate(name, scn)
        plot_case(logs, outdir, scn.name, scn=scn)
        start = scn.fault_time if scn.fault_time is not None else 0.0
        scn_metrics = {name: metrics(log, start_time=start) for name, log in logs.items()}
        all_metrics[scn.name] = scn_metrics
        plot_metric_bars(scn_metrics, scn.name, outdir)
        if scn.name == 'failsafe_landing_fault':
            create_landing_gif(logs['robust'], scn, gif_outdir / 'failsafe_landing_fault_robust.gif')

    plot_aggregate_metrics(all_metrics, outdir)

    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(all_metrics, indent=2))
    print(json.dumps(all_metrics, indent=2))
    print(f'Wrote plots to {outdir}')
    print(f'Wrote gifs to {gif_outdir}')


if __name__ == '__main__':
    main()
