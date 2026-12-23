"""CPU-only comparison by default. Run with python -m impedance_playground.benchmark."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter, perf_counter_ns, sleep

import mujoco as mj
import numpy as np

from impedance_playground.cartesian import (
    DAMPING,
    MODES,
    STIFFNESS,
    CartesianImpedance,
    applied_wrench,
    contact_wrench,
)
from impedance_playground.experiments import (
    DURATIONS,
    NORMAL,
    NORMAL_LOAD,
    SURFACES,
    WIPE_END,
    WIPE_START,
    command,
    make_experiment,
)
from util.traj_viz import TrajectoryTrail


def simulate(exp, mode, mass=4.0, inertia=0.16, view=False):
    """Run one fixed-step trial. The viewer is optional and excluded from reports."""
    m, s = exp.model, exp.site
    controller = CartesianImpedance(m, s, mode, mass, inertia)
    d = mj.MjData(m)
    d.qpos[:] = exp.q0
    mj.mj_forward(m, d)
    contacts = np.zeros(6)
    dt = m.opt.timestep
    records = []
    viewer = None
    if view:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(m, d)
        actual = TrajectoryTrail(180)
        target = TrajectoryTrail(180, color=np.array([0.1, 0.8, 1.0, 0.9]))
        start = perf_counter()

    try:
        for k in range(round(DURATIONS[exp.task] / dt)):
            t = k * dt
            ref, load = command(exp, t)
            mj.mj_step1(m, d)
            # Apply the scripted load exactly once, at the site, to every plant.
            d.qfrc_applied[:] = 0
            if load.any():
                mj.mj_applyFT(m, d, load[:3], load[3:], d.site_xpos[s], controller.body, d.qfrc_applied)
            external = contacts + load
            if view:
                external += applied_wrench(m, d, s)
            tic = perf_counter_ns()
            tau = controller.torque(d, ref, external)
            compute_us = (perf_counter_ns() - tic) * 1e-3
            d.ctrl[:] = tau
            pos = d.site_xpos[s].copy()
            R = d.site_xmat[s].reshape(3, 3)
            angle = np.arccos(np.clip((np.trace(R.T @ ref.rotation) - 1) / 2, -1, 1))
            mj.mj_step2(m, d)
            if abs(d.time - t - dt) > 1e-8 or not np.isfinite(d.qpos).all():
                raise RuntimeError(f"Simulation reset or diverged at {t:.3f}s")
            # Last solved contact is available for the NEXT sample, no preview.
            contacts = contact_wrench(m, d, s)
            saturation = np.any(np.abs(tau - d.qfrc_actuator) > 1e-7)
            records.append(
                (
                    t,
                    *pos,
                    *ref.position,
                    np.rad2deg(angle),
                    load[0],
                    contacts[:3] @ NORMAL,
                    np.max(np.abs(d.qfrc_actuator)),
                    saturation,
                    compute_us,
                )
            )
            if view and k % 10 == 0:
                if not viewer.is_running():
                    break
                actual.update(pos)
                target.update(ref.position)
                with viewer.lock():
                    actual.draw(viewer, target.draw(viewer))
                viewer.sync()
                sleep(max(0, start + d.time - perf_counter()))
    finally:
        if viewer is not None:
            viewer.close()

    columns = (
        "time_s",
        "x_m",
        "y_m",
        "z_m",
        "ref_x_m",
        "ref_y_m",
        "ref_z_m",
        "angle_deg",
        "push_N",
        "normal_N",
        "torque_Nm",
        "saturated",
        "compute_us",
    )
    trace = dict(zip(columns, np.asarray(records).T))
    err = np.column_stack([trace[a + "_m"] - trace["ref_" + a + "_m"] for a in "xyz"])
    trace["error_mm"] = 1000 * np.linalg.norm(err, axis=1)
    tangent = err - np.outer(err @ NORMAL, NORMAL)
    trace["tangent_mm"] = 1000 * np.linalg.norm(tangent, axis=1)
    return trace


def rms(x):
    return np.sqrt(np.mean(x * x))


def summarize(task, mode, trace):
    t = trace["time_s"]
    wipe = task in SURFACES
    window = (t >= WIPE_START) & (t < WIPE_END)
    force = trace["normal_N"]
    err = trace["error_mm"]
    return {
        "task": task,
        "controller": mode,
        "rmse_mm": rms(err),
        "peak_mm": err.max(),
        "final_mm": err[-1],
        "rotation_rms_deg": rms(trace["angle_deg"]),
        "peak_Nm": trace["torque_Nm"].max(),
        "saturation_pct": 100 * trace["saturated"].mean(),
        "median_us": np.median(trace["compute_us"][50:]),
        "p95_us": np.percentile(trace["compute_us"][50:], 95),
        "tangent_rmse_mm": rms(trace["tangent_mm"][window]) if wipe else None,
        "normal_rmse_N": rms(force[window] - NORMAL_LOAD) if wipe else None,
        "normal_peak_N": force.max() if wipe else None,
        "contact_pct": 100 * np.mean(force[window] > 0.1) if wipe else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=DURATIONS, help="Default: all")
    parser.add_argument("--controller", choices=MODES, help="Default: all")
    parser.add_argument("--mass", type=float, default=4.0, help="Shaped mass in kg")
    parser.add_argument("--inertia", type=float, default=0.16, help="Shaped inertia in kg m²")
    parser.add_argument("--ideal", action="store_true", help="Disable joint damping and friction loss")
    parser.add_argument(
        "--view", action="store_true", help="Interact with one trial instead of logging"
    )
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.view:
        if not (args.task and args.controller):
            parser.error("--view requires --task and --controller")
        simulate(make_experiment(args.task, args.ideal), args.controller, args.mass, args.inertia, True)
        return

    tasks = [args.task] if args.task else list(DURATIONS)
    modes = [args.controller] if args.controller else MODES
    out = args.out / ("ideal" if args.ideal else "stock")
    if args.task or args.controller:
        out /= f"{args.task or 'all'}_{args.controller or 'all'}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    traces = {}
    metadata = {
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "ideal": args.ideal,
        "mass_kg": args.mass,
        "inertia_kg_m2": args.inertia,
        "controllers": modes,
        "stiffness": STIFFNESS,
        "damping": DAMPING,
        "tasks": {},
    }
    for task in tasks:
        exp = make_experiment(task, args.ideal)
        metadata["tasks"][task] = {
            "q0": exp.q0.tolist(),
            "dt_s": exp.model.opt.timestep,
            "duration_s": DURATIONS[task],
        }
        for mode in modes:
            trace = simulate(exp, mode, args.mass, args.inertia)
            traces[task, mode] = trace
            row = summarize(task, mode, trace)
            rows.append(row)
            print(
                f"{task:14} {mode:9} RMS {row['rmse_mm']:7.3f} mm   "
                f"peak {row['peak_mm']:7.3f} mm   saturation {row['saturation_pct']:5.2f}%"
            )
            np.savetxt(
                out / f"{task}_{mode}.csv",
                np.column_stack(list(trace.values())),
                delimiter=",",
                header=",".join(trace),
                comments="",
                fmt="%.9g",
            )
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(float(v), 6) if isinstance(v, np.floating) else v for k, v in row.items()}
            )
    (out / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if not args.task and not args.controller:
        from impedance_playground.plot_benchmark import plot_comparison

        plot_comparison(traces, rows, metadata, out / "comparison.png")
    print(f"Wrote {out.resolve()}")


if __name__ == "__main__":
    main()
