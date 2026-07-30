"""Regenerate all static figures and CSVs in results/ from the default simulation.

Usage:
    python scripts/generate_results.py

Runs the same simulation as the Streamlit app (default config, quantum-grade
magnetometer noise) and writes:
    results/metrics.csv
    results/time_series.csv
    results/trajectory_map.png
    results/position_error.png
    results/gnss_residual_monitor.png
    results/rmse_after_spoof.png
    results/magnetometer_stream.png
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import (
    DemoConfig,
    compute_metrics,
    make_magnetic_map,
    run_particle_filter,
    simulate_sensors,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    cfg = DemoConfig()
    mag_noise = cfg.quantum_mag_noise_nt

    xs, ys, Bmap = make_magnetic_map(cfg)
    data = simulate_sensors(cfg, xs, ys, Bmap, mag_noise)
    pf = run_particle_filter(cfg, xs, ys, Bmap, data, mag_sigma=max(mag_noise, 1.5))

    truth, gps, dead, est = data["truth"], data["gps"], data["dead"], pf["estimate"]
    spoof_start = int(data["spoof_start"][0])
    t = np.arange(cfg.n_steps)

    trusted = pf["gps_trusted"]
    detect_step = int(np.argmax(~trusted)) if (~trusted).any() else -1
    print(f"Spoof starts at step {spoof_start}, detected at step {detect_step}")

    # ---- metrics.csv
    metrics = compute_metrics(truth, gps, dead, est, spoof_start)
    metrics.columns = ["Method", "RMSE all [m]", "RMSE after spoof [m]", "Final error [m]"]
    metrics.to_csv(os.path.join(RESULTS_DIR, "metrics.csv"), index=False)
    print(metrics.round(1).to_string(index=False))

    # ---- time_series.csv
    pd.DataFrame(
        {
            "step": t,
            "gps_error_m": np.linalg.norm(gps - truth, axis=1),
            "dead_error_m": np.linalg.norm(dead - truth, axis=1),
            "magnav_error_m": np.linalg.norm(est - truth, axis=1),
            "uncertainty_m": pf["uncertainty"],
            "gps_residual_m": pf["gps_residual"],
            "gps_trusted": trusted.astype(int),
            "mag_meas_nt": data["mag_meas"],
            "true_B_nt": data["true_B"],
        }
    ).to_csv(os.path.join(RESULTS_DIR, "time_series.csv"), index=False)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, name), dpi=150)
        plt.close(fig)
        print(f"wrote results/{name}")

    # ---- trajectory map
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.pcolormesh(xs, ys, Bmap, cmap="viridis", shading="auto", alpha=0.85)
    fig.colorbar(im, ax=ax, label="nT")
    ax.plot(truth[:, 0], truth[:, 1], "w-", lw=2.5, label="Ground truth")
    ax.plot(gps[:, 0], gps[:, 1], "r:", lw=1.5, label="GNSS / GPS (spoofed)")
    ax.plot(dead[:, 0], dead[:, 1], "--", color="orange", lw=1.5, label="Dead reckoning / INS")
    ax.plot(est[:, 0], est[:, 1], "c-", lw=2.5, label="Q-MagNav estimate")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("Q-MagNav: GNSS spoofing vs magnetic-map-aided localization")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_aspect("equal")
    save(fig, "trajectory_map.png")

    # ---- position error
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, np.linalg.norm(gps - truth, axis=1), label="GPS error")
    ax.plot(t, np.linalg.norm(dead - truth, axis=1), label="Dead reckoning error")
    ax.plot(t, np.linalg.norm(est - truth, axis=1), label="Q-MagNav error")
    ax.plot(t, pf["uncertainty"], "--", label="Q-MagNav uncertainty")
    ax.axvline(spoof_start, ls=":", color="k", label="spoof starts")
    ax.set_xlabel("time step"); ax.set_ylabel("meters")
    ax.set_title("Position error and uncertainty"); ax.legend(fontsize=8)
    save(fig, "position_error.png")

    # ---- GNSS residual monitor
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, pf["gps_residual"], label="GNSS residual vs fused estimate")
    ax.axhline(cfg.gps_residual_threshold_m, ls="--", color="r", label="spoof threshold")
    ax.axvline(spoof_start, ls=":", color="k", label="actual spoof starts")
    if detect_step >= 0:
        ax.axvline(detect_step, ls="-.", color="purple", label=f"detected (step {detect_step})")
    ax.set_xlabel("time step"); ax.set_ylabel("residual [m]")
    ax.set_title("GNSS trust monitor"); ax.legend(fontsize=8)
    save(fig, "gnss_residual_monitor.png")

    # ---- RMSE after spoof bar chart
    fig, ax = plt.subplots(figsize=(7, 4))
    vals = metrics["RMSE after spoof [m]"].to_numpy()
    bars = ax.bar(metrics["Method"], vals, color=["tab:red", "tab:orange", "tab:cyan"])
    ax.bar_label(bars, fmt="%.0f m")
    ax.set_ylabel("RMSE after spoof [m]")
    ax.set_title("RMSE after GNSS spoofing")
    save(fig, "rmse_after_spoof.png")

    # ---- magnetometer stream
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, data["mag_meas"], label="Measured magnetic field")
    ax.plot(t, data["true_B"], "--", label="True map field at real position")
    ax.axvline(spoof_start, ls=":", color="k", label="GNSS spoof starts")
    ax.set_xlabel("time step"); ax.set_ylabel("magnetic field [nT]")
    ax.set_title("Magnetometer stream"); ax.legend(fontsize=8)
    save(fig, "magnetometer_stream.png")


if __name__ == "__main__":
    main()
