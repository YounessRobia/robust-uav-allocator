# Robust UAV Control Allocation Demo

[![python](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![status](https://img.shields.io/badge/status-research%20demo-orange)]()

A self-contained, pure-Python benchmark for **fault-tolerant control allocation**
on a quadrotor UAV. The demo isolates and visualizes how four allocation
strategies behave when the vehicle is healthy, disturbed, or faulted - from
a naive inverse mixer up to a motor-level Model Predictive Controller that
explicitly anticipates the first-order actuator lag.

| ![failsafe headline](results/gifs/failsafe_landing_fault_comparison.gif) |
|:--:|
| *Four controllers, one fault, one descent - the `failsafe_landing_fault` scenario. Motor-level MPC (bottom-right) halves the peak position error and eliminates motor saturation.* |

---

## Table of contents

- [1. The problem](#1-the-problem)
- [2. Controllers compared](#2-controllers-compared)
- [3. Quick start](#3-quick-start)
- [4. Featured scenarios](#4-featured-scenarios)
- [5. Full benchmark coverage](#5-full-benchmark-coverage)
---

## 1. The problem

A quadrotor outer-loop controller produces a desired virtual wrench

```math
\nu_d = \begin{bmatrix} T_d & \tau_{x,d} & \tau_{y,d} & \tau_{z,d} \end{bmatrix}^\top
```

(total thrust + body torques). The vehicle does not have those four signals
as inputs - it has four motor commands `u \in \mathbb{R}^4`. The allocator
solves

```math
\nu_d \;\rightarrow\; u \in [u_{\min},\,u_{\max}]^4
\quad\text{such that}\quad
B_{\hat\rho}\,u \approx \nu_d.
```

Here `B` is the X-configuration mixer and the **effective** mixer under
motor degradation is

```math
B_{\hat\rho} \;=\; B \,\operatorname{diag}(\hat\rho_1,\,\hat\rho_2,\,\hat\rho_3,\,\hat\rho_4),
\qquad
\hat\rho_i \in [0,1].
```

`\hat\rho_i = 1` is a healthy motor, `0` is a fully dead motor, intermediate
values model partial loss of effectiveness (a damaged propeller, an ESC
limit, an aged battery, etc.). The allocator only ever sees `\hat\rho`,
the *estimate* supplied by an observer, never the true plant value.

Each motor also has first-order spool-up dynamics:

```math
\dot f_i \;=\; \frac{1}{\tau_m}\bigl(u_i - f_i\bigr),
\qquad
T_i \;=\; \rho_i\,f_i.
```

The motor lag `\tau_m \approx 45\,\text{ms}` is the dominant unmodelled
dynamic for any static (one-shot) allocator. It is also the main quantity
the MPC variant exploits.

---

## 2. Controllers compared

| key       | label                          | observer of `\hat\rho` | predicts motor lag | reduced-attitude under fault |
|-----------|--------------------------------|------------------------|--------------------|------------------------------|
| `inverse` | Naive inverse mixer            | no                     | no                 | no                           |
| `qp`      | Standard constrained QP        | no                     | no                 | no                           |
| `robust`  | Robust fault-tolerant QP       | yes                    | no                 | yes                          |
| `mpc`     | **Motor-level MPC (this work)** | yes                    | **yes (N=8)**      | yes                          |

### 2.1 Inverse mixer

```math
u \;=\; \operatorname{clip}\!\bigl(B^{-1}\nu_d,\; u_{\min},\, u_{\max}\bigr).
```

Cheap, blind to motor health and to motor bounds (saturation kicks in only
after the inversion).

### 2.2 Standard QP

Bounded weighted least-squares, ignoring fault information:

```math
\min_u\;\bigl\|W_\nu(B\,u-\nu_d)\bigr\|^2
\;+\;\lambda_u\,\|u-u_{\text{trim}}\|^2
\;+\;\lambda_{\Delta u}\,\|u-u_{\text{prev}}\|^2
```

subject to `u_{\min} \le u \le u_{\max}` and `|u-u_{\text{prev}}| \le \Delta u_{\max}`.

### 2.3 Robust fault-tolerant QP

Same cost, but the mixer is `B_{\hat\rho}` (effectiveness-aware), and the
weighting matrix `W_\nu` switches to a fault profile that **relaxes yaw**
once `\min_i \hat\rho_i` falls below a threshold:

```math
W_\nu^{\text{fault}}
\;=\;\operatorname{diag}\!\bigl(w_T,\,w_x,\,w_y,\,w_z\bigr),
\qquad
w_T,\,w_x,\,w_y \;\gg\; w_z.
```

Plain words: *preserve thrust, roll and pitch authority; sacrifice yaw if
you must*.

### 2.4 Motor-level MPC

A receding-horizon QP that explicitly carries the motor-lag dynamics into
the optimization. Decision variable
`U = [u_0;\dots;u_{N-1}] \in \mathbb{R}^{4N}` with `N=8` and `dt = 10\,\text{ms}`.

Predicted motor states:

```math
f_{k+1} \;=\; (1-\alpha)\,f_k + \alpha\,u_k,
\qquad
\alpha \;=\; \frac{dt}{\tau_m}.
```

Stacked cost:

```math
J(U) \;=\; \sum_{k=0}^{N-1}\!\Bigl[
\bigl\|W_\nu\bigl(B_{\hat\rho}\,f_{k+1}-\nu_d\bigr)\bigr\|^2
+\lambda_u\,\|u_k-u_{\text{trim}}\|^2
+\lambda_{\Delta u}\,\|u_k-u_{k-1}\|^2
\Bigr],
```

with `u_{-1} = u_{\text{prev}}`. Bounds: `u_{\min} \le u_k \le u_{\max}` for
every horizon step; the *applied* step additionally satisfies
`|u_0 - u_{\text{prev}}| \le \Delta u_{\max}` (hard slew). The QP is
condensed into a single bounded least-squares problem and solved with
`scipy.optimize.lsq_linear`. Only `u_0` is applied; the tail of the plan
acts as a soft slew-rate regularizer.

---

## 3. Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib imageio pillow

# Static figures + per-scenario JSON metrics
python examples/run_benchmark.py

# 2x2 4-controller animated comparison GIFs (skips existing ones; use --force to rebuild)
python examples/run_animated_benchmark.py

# Unit tests
pytest -q
```

Outputs land in:

```text
results/metrics.json
results/figures/*.png
results/gifs/*.gif
```

---

## 4. Featured scenarios

Three scenarios best showcase the differences between the four controllers.

### 4.1 `failsafe_landing_fault` - emergency descent after a fault

> **In plain words:** the drone is hovering when one motor weakens to ~55%.
> Instead of trying to keep flying, the autopilot triggers an emergency
> procedure: abandon the mission, descend straight down to the ground in a
> controlled way, and try to land safely.

![failsafe_landing_fault animation](results/gifs/failsafe_landing_fault_comparison.gif)

| controller          | pos RMSE [m] | peak pos err [m] | thrust slack [N] | sat. time frac. |
|---------------------|--------------|------------------|-------------------|------------------|
| Naive inverse       | 0.806        | 0.969            | ~0                | 0                |
| Standard QP         | 0.816        | 1.036            | ~0                | 0                |
| Robust QP           | 0.103        | 0.241            | 0.101             | 0.066            |
| **Motor-level MPC** | **0.096**    | **0.116**        | **0.00128**       | **0.000**        |

The robust QP already wins decisively against the fault-blind controllers
(~8x lower position RMSE). The MPC then halves the peak position error
again, drops the thrust slack RMSE by ~79x, and completely eliminates motor
saturation - all by pre-loading the motor command across the actuator lag
rather than reacting to it.

### 4.2 `dynamic_lemniscate_fault` - acrobatic trajectory with a partial fault

> **In plain words:** the drone is asked to fly a 3D figure-eight (up, down,
> left, right, with a yaw sweep) while one motor weakens to 60% mid-flight
> and a wind gust hits it.

![dynamic_lemniscate_fault animation](results/gifs/dynamic_lemniscate_fault_comparison.gif)

| controller          | pos RMSE [m] | peak pos err [m] | yaw slack [N.m] |
|---------------------|--------------|------------------|------------------|
| Naive inverse       | 0.518        | 0.777            | ~0               |
| Standard QP         | 0.518        | 0.775            | 0.058            |
| Robust QP           | 0.553        | 0.923            | 0.379            |
| **Motor-level MPC** | **0.507**    | **0.745**        | 0.379            |

This is the most informative scenario: aggressive dynamics **and** fault.
The reactive robust QP actually pays a transient penalty here and ends up
slightly *worse* on RMSE than the fault-blind controllers. The MPC is the
only controller that beats both fault-blind and reactive baselines, by
absorbing the yaw-sacrifice transient inside its horizon.

### 4.3 `partial_fault_gust` - sideways step move under partial fault and gust

> **In plain words:** the drone is told to make a sideways step move. Part-
> way through, one motor weakens to ~55% power and a wind gust pushes it
> off course.

![partial_fault_gust animation](results/gifs/partial_fault_gust_comparison.gif)

| controller          | pos RMSE [m] | peak pos err [m] | yaw slack [N.m] |
|---------------------|--------------|------------------|------------------|
| Naive inverse       | 0.619        | 0.745            | ~0               |
| Standard QP         | 0.607        | 0.768            | 0.075            |
| Robust QP           | 0.434        | 0.619            | 0.384            |
| **Motor-level MPC** | **0.414**    | **0.541**        | 0.383            |

The fault-aware controllers cut position RMSE by ~32% versus the
fault-blind ones; the MPC then adds another ~5% on RMSE and ~13% on peak
error.

---

## 5. Full benchmark coverage

### 5.1 Cross-scenario summary

![cross-scenario controller comparison](results/figures/cross_scenario_controller_metrics.png)

Six navigation/control metrics, grouped by scenario, with one bar per
controller. The ~95-97 deg attitude RMSE for `robust`/`mpc` under fault
is intentional - it is the yaw-sacrifice cost of the reduced-attitude
mode and is what allows them to keep thrust/roll/pitch authority.

### 5.2 All animated comparisons

In addition to the three featured GIFs above, the repository ships
seven more 2x2 comparison animations:

| scenario | what it tests |
|---|---|
| [nominal_circle](results/gifs/nominal_circle_comparison.gif) | Healthy circle - sanity baseline. |
| [complete_failure](results/gifs/complete_failure_comparison.gif) | One motor fully dead. Vehicle is uncontrollable; tests *how gracefully* each controller fails. |
| [ascending_helix](results/gifs/ascending_helix_comparison.gif) | 3D spiral climb with 60% thrust loss on one motor mid-climb. |
| [crosswind_circle](results/gifs/crosswind_circle_comparison.gif) | Sustained 1.8 N side gust on a circular path. No fault. |
| [progressive_degradation](results/gifs/progressive_degradation_comparison.gif) | Hover with one motor fading 100% -> 10% over 4 s. |
| [slalom_dual_fault](results/gifs/slalom_dual_fault_comparison.gif) | Slalom path; **two** motors drop to 50% simultaneously. |
| [emergency_rth](results/gifs/emergency_rth_comparison.gif) | Circle flight; one motor fully dies, then emergency descent. |

Per-scenario time-series figures, motor-command plots, effectiveness traces
and aggregate bar dashboards are available in `results/figures/*.png`.

---

## License

Research demo, MIT-style permissive use - see source headers for details.
