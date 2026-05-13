"""
Animated benchmark for the robust UAV control allocator.

Produces one 2x2 comparison GIF per scenario in results/gifs/.  Each GIF
shows the four controllers (naive inverse, QP, robust, motor-level MPC)
side-by-side in a 3D view with motor-health discs.

By default the script skips scenarios whose GIF already exists; pass
`--force` to re-render everything.

Run:
    python examples/run_animated_benchmark.py
    python examples/run_animated_benchmark.py --force
"""
# Import animate first — it applies the mpl_toolkits namespace fix before
# any other matplotlib import can pick up the conflicting system package.
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ruavca.animate import UAVAnimator   # noqa: E402  must precede other mpl imports

import numpy as np
from ruavca.simulate import Scenario, simulate

ALLOCATORS = ["inverse", "qp", "robust", "mpc"]
GIF_DIR    = ROOT / "results" / "gifs"


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

def scenario_ascending_helix() -> Scenario:
    """Ascending helix. Motor 0 degrades to 40 % at t=4 s.
    Tests 3-D path fidelity under partial fault mid-climb."""
    return Scenario(
        name="ascending_helix",
        duration=10.0,
        trajectory="helix",
        fault_time=4.0,
        fault_motor=0,
        fault_level=0.40,
    )


def scenario_crosswind_circle() -> Scenario:
    """Circular flight with a sustained 1.8 N lateral gust from t=2.5 s.
    Tests disturbance rejection — no motor fault."""
    return Scenario(
        name="crosswind_circle",
        duration=8.0,
        trajectory="circle",
        gust_time=2.5,
        gust_force=np.array([1.8, 0.0, 0.0]),
        torque_disturbance=np.array([0.03, 0.0, 0.0]),
    )


def scenario_progressive_degradation() -> Scenario:
    """Hover. Motor 0 ramps linearly from 100 % → 10 % over t=3–7 s.
    Highlights gradual observer adaptation vs abrupt fault handling."""
    return Scenario(
        name="progressive_degradation",
        duration=10.0,
        trajectory="hover",
        fault_time=3.0,
        fault_motor=0,
        fault_level=0.10,
        fault_ramp_duration=4.0,
    )


def scenario_slalom_dual_fault() -> Scenario:
    """Sinusoidal slalom trajectory. Motors 1 and 2 both degrade to 50 % at t=2 s.
    Tests multi-motor fault on a dynamic lateral manoeuvre."""
    return Scenario(
        name="slalom_dual_fault",
        duration=8.0,
        trajectory="slalom",
        fault_time=2.0,
        fault_motor=1,
        fault_level=0.50,
        fault_motor2=2,
        fault_level2=0.50,
    )


def scenario_emergency_rth() -> Scenario:
    """Circle flight. Motor 1 fails completely at t=3 s, then failsafe descent.
    Tests emergency return-to-home under complete motor loss."""
    return Scenario(
        name="emergency_rth",
        duration=10.0,
        trajectory="circle",
        fault_time=3.0,
        fault_motor=1,
        fault_level=0.0,
        reduced_after_failure=True,
        landing_after_fault=True,
        landing_rate=0.22,
        ground_z=0.10,
    )


# Scenarios that were originally static-only in `run_benchmark.py`.  They
# are mirrored here so the animated benchmark covers every scenario.

def scenario_nominal_circle() -> Scenario:
    """Healthy circular flight - sanity baseline."""
    return Scenario(name="nominal_circle", duration=8.0, trajectory="circle")


def scenario_partial_fault_gust() -> Scenario:
    """Step lateral move; motor 1 drops to 55 % at t=2.5 s with a side gust."""
    return Scenario(
        name="partial_fault_gust",
        duration=8.0,
        trajectory="step",
        fault_time=2.5,
        fault_motor=1,
        fault_level=0.55,
        gust_time=3.0,
        gust_force=np.array([1.2, -0.4, 0.0]),
        torque_disturbance=np.array([0.02, -0.015, 0.0]),
    )


def scenario_complete_failure() -> Scenario:
    """Hover; motor 1 dies completely at t=2 s with a small gust.
    The vehicle is structurally uncontrollable - tests graceful degradation."""
    return Scenario(
        name="complete_failure",
        duration=7.0,
        trajectory="hover",
        fault_time=2.0,
        fault_motor=1,
        fault_level=0.0,
        gust_time=2.2,
        gust_force=np.array([0.4, 0.0, 0.0]),
        reduced_after_failure=True,
    )


def scenario_dynamic_lemniscate_fault() -> Scenario:
    """3D figure-eight trajectory + 40 % thrust loss on motor 1 + gust."""
    return Scenario(
        name="dynamic_lemniscate_fault",
        duration=10.0,
        trajectory="lemniscate",
        fault_time=3.0,
        fault_motor=1,
        fault_level=0.6,
        gust_time=4.2,
        gust_force=np.array([1.1, -0.8, 0.15]),
        torque_disturbance=np.array([0.03, -0.02, 0.0]),
    )


def scenario_failsafe_landing_fault() -> Scenario:
    """Hover; motor 1 weakens to 55 % then a programmed descent to the ground."""
    return Scenario(
        name="failsafe_landing_fault",
        duration=8.5,
        trajectory="hover",
        fault_time=2.4,
        fault_motor=1,
        fault_level=0.55,
        gust_time=2.8,
        gust_force=np.array([0.25, -0.08, 0.0]),
        torque_disturbance=np.array([0.01, -0.01, 0.0]),
        reduced_after_failure=True,
        landing_after_fault=True,
        landing_rate=0.22,
        ground_z=0.05,
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_scenario(scn: Scenario, animator: UAVAnimator, force: bool = False) -> None:
    gif_path = GIF_DIR / f"{scn.name}_comparison.gif"
    if gif_path.exists() and not force:
        print(f"\n=== {scn.name} === (skipped: {gif_path.name} already exists)")
        return
    print(f"\n=== {scn.name} ===")
    logs = {}
    for name in ALLOCATORS:
        print(f"  simulating [{name}] ...")
        logs[name] = simulate(name, scn)
    animator.render(logs, scn, gif_path)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="2x2 animated comparison benchmark")
    parser.add_argument("--force", action="store_true",
                        help="Re-render GIFs even if they already exist.")
    args = parser.parse_args()

    GIF_DIR.mkdir(parents=True, exist_ok=True)
    animator = UAVAnimator(fps=20, dpi=80)

    scenarios = [
        # Originally animated.
        scenario_ascending_helix(),
        scenario_crosswind_circle(),
        scenario_progressive_degradation(),
        scenario_slalom_dual_fault(),
        scenario_emergency_rth(),
        # Mirrors of the static benchmark - now also animated.
        scenario_nominal_circle(),
        scenario_partial_fault_gust(),
        scenario_complete_failure(),
        scenario_dynamic_lemniscate_fault(),
        scenario_failsafe_landing_fault(),
    ]

    for scn in scenarios:
        run_scenario(scn, animator, force=args.force)

    print(f"\nAll GIFs saved to {GIF_DIR}")


if __name__ == "__main__":
    main()
