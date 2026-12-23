# Comparing Cartesian impedance on the xArm7

Run the [setup and benchmark commands](../README.md#compare-cartesian-impedance-on-the-xarm7) from the repository root. For a quick check, use `uv run python -m impedance_playground.benchmark --task push`. To change the shaped controller's virtual inertia, add `--mass 6 --inertia 0.2 --out runs/heavier`. Each value applies to all three axes of its block.

## What changes between controllers

[CartesianImpedance](../impedance_playground/cartesian.py) uses the world-frame Jacobian at `attachment_site`. The first three entries of a wrench are force in N and the last three are moment in N m about the site. The reference supplies a world twist and its derivative. All three modes use the same positional and rotational spring errors, velocity feedback and rigid-body bias.

$$
S=-K e-D(V-V_d), \qquad
a=\dot V_d-\dot J\dot q, \qquad
\Lambda=(JM^{-1}J^T)^{-1}
$$

All three command $\tau=h+J^T F$, where $h$ is MuJoCo's `qfrc_bias`. The following expressions define $F$.

| Mode | Commanded wrench | Inputs beyond pose and velocity |
|---|---|---|
| `baseline` | $S$ | Original spring and damper only |
| `natural` | $S+\Lambda a$ | Reference acceleration, inertia and Jacobian derivative |
| `shaped` | $\Lambda[a+M_d^{-1}(S+\hat F_{ext})]-\hat F_{ext}$ | Same dynamics plus an external wrench estimate |

The shaped controller subtracts the estimated load because the environment already applies it to the arm. The simulated push is known at the current tick. Physical contacts use the previous solved sample (2 ms old). We rotate each contact wrench into world axes and shift its moment to the tool site before adding it. The estimate covers the tool body only. The interactive viewer also accounts for perturbations on that body. No wrist sensor noise or delay beyond that contact sample is simulated.

The original orientation spring uses the skew part of the relative rotation. Its small-angle behavior is local. At 180° the spring error vanishes. The controller solves for task forces using MuJoCo's mass factorization and drops singular values of $JM^{-1}J^T$ below a relative threshold of $10^{-5}$. The requested acceleration depends on task rank, actuator authority and the accuracy of the dynamics and load estimate.

## Trials

The [runner](../impedance_playground/benchmark.py) creates fresh simulation data for every trial. It updates kinematics before computing torques. The [commands](../impedance_playground/experiments.py) depend only on time and the starting configuration.

| Task | Input | What to compare |
|---|---|---|
| `tracking` | Two passes through a 3D curve with ±0.28 rad yaw over 6 s | Position and orientation RMS error |
| `push` | Hold the home pose for 3 s. Apply 20 N along world X from 0.5 to 0.8 s | Peak deflection and residual error after release |
| `push_extended` | Repeat at 565 mm horizontal reach, up from 400 mm | Effect of posture on the same physical impulse |
| `glide` | Press a spherical probe against a 12° plate, draw a figure eight, then withdraw | Tangential error and normal force with frictionless contact |
| `wipe` | Repeat with sliding friction coefficient 0.25 | Contact loss, tangential error and peak normal force |

The surface tasks put the equilibrium point 10 mm beyond first contact for a nominal 10 N load at 1000 N/m. This is an open-loop depth command. There is no independent force regulator. The plate collides only with the probe. The original viewer's figure eight starts 200 mm from home, so the scored trajectories use quintic time scaling and start at rest at the current pose.

Use `--view --task glide --controller natural` to watch a trial. Cyan shows the reference and red shows the measured path. Interactive trials skip file output to keep manual perturbations separate from scored runs.

## Saved measurements

The sample below used MuJoCo 3.3.7, NumPy 2.3.4 and Python 3.12 in WSL, with one numerical worker, a 2 ms timestep and the [published xArm model](https://github.com/wengmister/mujoco_menagerie/tree/30c2a0b9ffbce5c25e6bb13c268dfa6fb2a5f793/ufactory_xarm7). The old submodule pin could not be fetched. The replacement contains the passive xArm7 model used here. The separate admittance scene still needs its missing XML.

Every trial uses the original gains. Translational stiffness and damping are 1000 N/m and 50 N s/m. Rotational values are 500 N m/rad and 2 N m s/rad. The default shaped inertia is 4 kg and 0.16 kg m² per axis.

| Metric | Baseline | Natural | Shaped |
|---|---:|---:|---:|
| Stock tracking RMS (mm) | 13.209 | 13.309 | 10.389 |
| Tracking RMS without joint damping and friction loss (mm) | 5.217 | 0.058 | 0.056 |
| Stock push peak at home (mm) | 10.22 | 10.22 | 14.01 |
| Stock push residual at home (mm) | 5.58 | 5.58 | 0.57 |
| Stock push peak at longer reach (mm) | 8.14 | 8.15 | 17.46 |
| Stock glide contact (%) | 100 | 100 | 100 |
| Stock wipe contact (%) | 64.95 | 65.80 | 60.80 |
| Stock wipe tangential RMS (mm) | 18.03 | 18.28 | 13.14 |
| Stock wipe normal force RMS error (N) | 8.79 | 8.53 | 9.23 |
| Stock wipe peak normal force (N) | 30.38 | 30.21 | 39.48 |

[Stock summary](results/stock/summary.csv) · [Stock parameters](results/stock/config.json) · [Ideal summary](results/ideal/summary.csv) · [Ideal parameters](results/ideal/config.json)

![Stock xArm7 path, deflection and contact measurements](results/stock/comparison.png)

![Same trials without joint damping and friction loss](results/ideal/comparison.png)

## Reading the files

- The runner writes one trace per task and controller. Partial selections use a separate subfolder. A full sweep also produces `comparison.png`.
- `rmse_mm` uses the norm of the 3D position error over the entire run. `rotation_rms_deg` uses the angle of the relative rotation. For the surface tasks, use `tangent_rmse_mm` to exclude deliberate penetration of the reference into the plate.
- Tangential error, force RMS error and contact fraction use the sliding interval from 1 s inclusive to 5 s exclusive. Contact requires normal force above 0.1 N. Force RMS error includes dropouts. Peaks use the entire run. The chart averages force over 40 ms for visibility. All summary metrics use raw samples.
- `peak_Nm` reports the maximum absolute delivered joint torque. `saturation_pct` counts samples where any unit-gear xArm motor delivers a different torque from the command. No scored run clipped.
- `median_us` and `p95_us` time the controller call after 50 warm-up steps. These wall-clock measurements exclude the physics step, wrench collection, logging and rendering. They vary with machine load. All trials are deterministic simulation examples with fixed gains, no per-controller optimization and no hardware validation.
