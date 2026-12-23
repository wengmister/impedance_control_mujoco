"""Generate a static comparison from a full benchmark without an OpenGL context."""

import numpy as np
from matplotlib.figure import Figure

from impedance_playground.cartesian import MODES
from impedance_playground.experiments import (
    NORMAL_LOAD,
    PUSH_START,
    RELEASE,
    WIPE_END,
    WIPE_START,
)


def plot_comparison(traces, rows, metadata, output):
    stats = {(r["task"], r["controller"]): r for r in rows}
    ink, muted = "#132943", "#45617a"
    styles = [("#3057AB", "-"), ("#BE510A", (0, (5, 3))), ("#007C70", (0, (2, 1)))]
    fig = Figure(figsize=(13, 10), facecolor="white")
    axes = fig.subplots(3, 2)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.09, top=0.80, wspace=0.20, hspace=0.82)
    profile = (
        "Joint damping and friction loss disabled" if metadata["ideal"] else "Stock joint dynamics"
    )
    fig.text(0.075, 0.946, "xArm7   /   Cartesian impedance", size=22, weight="bold", color=ink)
    fig.text(
        0.075,
        0.904,
        f"{profile}     ·     Shaped inertia   {metadata['mass_kg']:g} kg  /  "
        f"{metadata['inertia_kg_m2']:g} kg m²     ·     "
        f"MuJoCo {metadata['mujoco']}",
        size=11,
        color=muted,
    )

    panels = [
        ("tracking", "3D path", "Position error (mm)", "error_mm", "RMS", "rmse_mm"),
        ("tracking", "Tool rotation", "Angle error (°)", "angle_deg", "RMS", "rotation_rms_deg"),
        ("push", "Push at home", "X displacement (mm)", "x_m", "Peak 3D", "peak_mm"),
        ("push_extended", "Push at longer reach", "X displacement (mm)", "x_m", "Peak 3D", "peak_mm"),
        ("glide", "Frictionless glide", "Normal force (N)", "normal_N", "Contact", "contact_pct"),
        ("wipe", "Sliding wipe", "Normal force (N)", "normal_N", "Contact", "contact_pct"),
    ]
    for ax, (task, title, label, key, stat, metric) in zip(axes.flat, panels):
        scale = 1
        if key == "angle_deg" and metadata["ideal"]:
            scale, label = 1000, "Angle error (mdeg)"
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=12, pad=12)
        ax.text(0.58, 1.095, stat, transform=ax.transAxes, fontsize=9, color=muted, ha="right")
        if key == "x_m":
            ax.axvspan(PUSH_START, RELEASE, color="#e7edf5")
        if key == "normal_N":
            ax.axhline(NORMAL_LOAD, color=muted, lw=1, ls=(0, (3, 3)))
        for i, (mode, (color, style)) in enumerate(zip(MODES, styles)):
            trace = traces[task, mode]
            x, y = trace["time_s"], trace[key]
            if key == "x_m":
                y = 1000 * (y - y[0])
            if key == "normal_N":
                mask = (x >= WIPE_START) & (x < WIPE_END)
                x, y = (v[mask].reshape(-1, 20).mean(axis=1) for v in (x, y))
            ax.plot(x, y * scale, color=color, ls=style, lw=1.9, label=mode.title())
            value = stats[task, mode][metric] * scale
            number = f"{value:.1f}%" if stat == "Contact" else f"{value:.3g}"
            ax.text(
                0.665 + 0.135 * i,
                1.095,
                number,
                transform=ax.transAxes,
                ha="center",
                weight="bold",
                color=color,
                size=10,
            )
        ax.margins(x=0, y=0.12)
        if key == "normal_N":
            ax.set_xlim(WIPE_START, WIPE_END)
        else:
            ax.set_xlim(0, metadata["tasks"][task]["duration_s"])
        if key != "x_m":
            ax.set_ylim(bottom=0)
        ax.set_ylabel(label, color=muted, size=10)
        ax.set_xlabel("Time (s)", color=muted, size=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bccbd7")
        ax.tick_params(axis="both", length=0, pad=6, labelsize=9, colors=muted)
        ax.grid(axis="y", color="#dfe7ef", linewidth=0.8)
        ax.set_axisbelow(True)
    for left, right in axes[1:]:
        low, high = np.array([left.get_ylim(), right.get_ylim()]).T
        left.set_ylim(low.min(), high.max())
        right.set_ylim(left.get_ylim())
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        ncol=3,
        frameon=False,
        labelcolor=ink,
        fontsize=11,
        handlelength=3.5,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.986),
    )
    fig.text(
        0.075,
        0.018,
        "Shading marks the 20 N push.   ·   Force curves show 40 ms averages.   "
        "·   Contact uses raw samples above 0.1 N.   ·   Dashed line marks 10 N.",
        color=muted,
        size=10,
    )
    fig.savefig(output, dpi=150)
