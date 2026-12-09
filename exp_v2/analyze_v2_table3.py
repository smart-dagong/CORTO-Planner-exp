#!/usr/bin/env python3
"""
Analyze V2 Table III (High-speed vmax=10, amax=5) and plot Fig. 6 (3D Medium Trajectory).
Compatible with Ubuntu 20.04 matplotlib 3.1.x and newer versions.
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def plot_fig6(map_path, traj_path, out_png, title_suffix=""):
    if not os.path.exists(map_path) or not os.path.exists(traj_path):
        print(f"[WARN] Missing map or traj for Fig. 6: {map_path} / {traj_path}")
        return

    mdata = json.load(open(map_path, encoding="utf-8"))
    tdf = pd.read_csv(traj_path)

    fig = plt.figure(figsize=(10.5, 5.4))
    ax = fig.add_subplot(111, projection="3d")

    # Draw obstacles
    theta_grid = np.linspace(0, 2 * np.pi, 14)
    z_grid = np.array([0.0, 3.0])
    T, Z = np.meshgrid(theta_grid, z_grid)
    for obs in mdata["obstacles"]:
        if obs["type"] == "cylinder":
            X = obs["x"] + obs["radius"] * np.cos(T)
            Y = obs["y"] + obs["radius"] * np.sin(T)
            ax.plot_surface(X, Y, Z, color="#555555", alpha=0.35, linewidth=0, shade=True)
        elif obs["type"] == "circle":
            ang = np.linspace(0, 2 * np.pi, 28)
            ly = obs["radius1"] * np.cos(ang)
            lz = obs["radius2"] * np.sin(ang)
            ct, st = np.cos(obs["theta"]), np.sin(obs["theta"])
            wx = -st * ly + obs["x"]
            wy = ct * ly + obs["y"]
            wz = lz + obs["z"]
            ax.plot(wx, wy, wz, color="#222222", linewidth=2.2, alpha=0.65)

    # Plot trajectory (ours in red, matching paper Fig. 6)
    ax.plot(tdf["x"], tdf["y"], tdf["z"], label="CORTO-Planner (ours)",
            color="#d62728", linewidth=3.0)

    # Use actual trajectory start/end (guaranteed to match JSON start/goal in V2)
    st_pt = [tdf["x"].iloc[0], tdf["y"].iloc[0], tdf["z"].iloc[0]]
    gl_pt = [tdf["x"].iloc[-1], tdf["y"].iloc[-1], tdf["z"].iloc[-1]]
    ax.scatter([st_pt[0]], [st_pt[1]], [st_pt[2]], c="#2ca02c", s=80, marker="o", label="Start")
    ax.scatter([gl_pt[0]], [gl_pt[1]], [gl_pt[2]], c="#ff7f0e", s=110, marker="*", label="Goal")

    ax.set_xlim(-15, 15)
    ax.set_ylim(-7.5, 7.5)
    ax.set_zlim(0, 3.0)
    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect([30, 15, 4.5])
    else:
        _orig_proj = ax.get_proj
        ax.get_proj = lambda: np.dot(_orig_proj(), np.diag([1.0, 0.5, 0.25, 1.0]))

    ax.view_init(elev=36, azim=-75)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    fig.suptitle(f"3D Trajectory in Official Medium Density Environment {title_suffix}",
                 fontsize=12, y=0.96)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=9, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_png, dpi=220)
    plt.close(fig)
    print("Saved Fig. 6 to:", out_png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="fixed", choices=["fixed", "random"])
    parser.add_argument("--nsweep", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0, help="Run index for Fig. 6 visualization")
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    res_dir = os.path.join(base, "results")
    log_dir = os.path.join(base, f"logs_t3_{args.mode}_ns{args.nsweep}")
    df = pd.read_csv(os.path.join(res_dir, f"table3_{args.mode}_ns{args.nsweep}_raw.csv"))

    print(f"\n=== Table III (V2-{args.mode}, n_sweep={args.nsweep}): High-Speed Performance (vmax=10, amax=5) ===")
    header = (f"{'Scenario':<8} {'Planner':<9} {'Succ(%)':<8} "
              f"{'Flight time (s)':<16} {'Avg. speed (m/s)':<17} "
              f"{'Clearance (m)':<14} {'Online T (ms)':<13}")
    print(header)
    print("-" * len(header))

    rows = []
    for sc in ["sparse", "medium", "dense"]:
        sub_all = df[(df["scenario"] == sc) & (df["planner"] == "ours")]
        if len(sub_all) == 0:
            continue
        ok = sub_all[(sub_all["success"] == 1) & (sub_all["clearance"] > 0.0)]
        succ_rate = 100.0 * len(ok) / len(sub_all)
        if len(ok) == 0:
            print(f"{sc:<8} {'ours':<9} {succ_rate:<8.1f} {'-':<16} {'-':<17} {'-':<14} {'-':<13}")
            continue
        ft_m, ft_s = ok["flight_time"].mean(), ok["flight_time"].std(ddof=0)
        sp_m, sp_s = ok["avg_speed"].mean(), ok["avg_speed"].std(ddof=0)
        clr_m = ok["clearance"].mean()
        ot_m = ok["online_t_ms"].mean()
        print(f"{sc:<8} {'ours':<9} {succ_rate:<8.1f} "
              f"{ft_m:.2f} ± {ft_s:<8.2f} {sp_m:.2f} ± {sp_s:<9.2f} "
              f"{clr_m:<14.2f} {ot_m:<13.1f}")
        rows.append({
            "scenario": sc, "planner": "ours",
            "success_pct": round(succ_rate, 1),
            "flight_time": f"{ft_m:.2f} ± {ft_s:.2f}",
            "avg_speed": f"{sp_m:.2f} ± {sp_s:.2f}",
            "clearance_m": round(clr_m, 2),
            "online_t_ms": round(ot_m, 1),
        })

    out_csv = os.path.join(res_dir, f"table3_{args.mode}_ns{args.nsweep}_summary.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("\nSaved Table III summary to:", out_csv)

    # Pick fastest successful medium run if requested seed failed
    med_ok = df[(df["scenario"] == "medium") & (df["success"] == 1)]
    vis_seed = args.seed
    if len(med_ok) > 0 and vis_seed not in med_ok["seed"].values:
        vis_seed = int(med_ok.sort_values("flight_time").iloc[0]["seed"])

    map_path = (os.path.join(base, "maps_fixed", "medium_bench.json")
                if args.mode == "fixed"
                else os.path.join(base, "maps_random", f"medium_{vis_seed}.json"))
    traj_path = os.path.join(log_dir, f"medium_ours_{vis_seed}.csv")
    out_fig = os.path.join(res_dir, f"fig6_medium_v2_{args.mode}_ns{args.nsweep}.png")
    plot_fig6(map_path, traj_path, out_fig, title_suffix=f"(V2-{args.mode}, run={vis_seed})")


if __name__ == "__main__":
    main()
