#!/usr/bin/env python3
"""
Analyze V2 Table I (Static Corridor Quality Comparison: Global vs Ours_m6 vs Ours_m15)
and plot Fig. 4(a) Top-Down Corridor Visualization.
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon


def plot_fig4a(vis_json_path, out_png):
    if not os.path.exists(vis_json_path):
        print(f"[WARN] Visualization JSON not found: {vis_json_path}")
        return
    vis = json.load(open(vis_json_path, encoding="utf-8"))
    map_data = json.load(open(vis["map_file"], encoding="utf-8"))
    ref_pts = np.array(vis["ref_path"])

    methods = [
        ("Global",   "Global (m = 1)",     "#1f77b4"),
        ("Ours_m6",  "Ours (m = 6)",       "#2ca02c"),
        ("Ours_m15", "Ours (m = 15)",      "#d95f02"),
    ]
    avail = [m for m in methods if m[0] in vis["corridors"]]
    if not avail:
        return

    fig, axes = plt.subplots(1, len(avail), figsize=(5.2 * len(avail), 4.4), sharex=True, sharey=True)
    if len(avail) == 1:
        axes = [axes]

    for ax, (key, title, color) in zip(axes, avail):
        cor = vis["corridors"][key]
        # Draw obstacles (top-down XY projection)
        for obs in map_data["obstacles"]:
            if obs["type"] == "cylinder":
                ax.add_patch(Circle((obs["x"], obs["y"]), obs["radius"],
                                    facecolor="#444444", edgecolor="#222222", alpha=0.65, linewidth=0.5))
            elif obs["type"] == "circle":
                ang = np.linspace(0, 2 * np.pi, 32)
                ly = obs["radius1"] * np.cos(ang)
                ct, st = np.cos(obs["theta"]), np.sin(obs["theta"])
                wx = -st * ly + obs["x"]
                wy = ct * ly + obs["y"]
                ax.plot(wx, wy, color="#666666", linewidth=1.8, alpha=0.7)

        # Draw corridor cross-section projections
        for ring in cor["rings"]:
            pts = np.array(ring)
            poly = Polygon(pts[:, :2], closed=True, facecolor=color, edgecolor=color,
                           alpha=0.14, linewidth=0.6)
            ax.add_patch(poly)

        # Reference path
        ax.plot(ref_pts[:, 0], ref_pts[:, 1], color="#cc0000", linewidth=2.0, label="Ref. Path")
        ax.scatter([ref_pts[0, 0]], [ref_pts[0, 1]], c="green", s=45, zorder=5)
        ax.scatter([ref_pts[-1, 0]], [ref_pts[-1, 1]], c="red", s=65, marker="*", zorder=5)

        ax.set_title(f"{title}\nVol={cor['vol']:.1f} m$^3$, AvgR={cor['avg_r']:.2f} m, MinR={cor['min_r']:.2f} m",
                     fontsize=10)
        ax.set_xlim(-15, 15)
        ax.set_ylim(-7.5, 7.5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (m)")
        ax.grid(True, linestyle="--", alpha=0.3)

    axes[0].set_ylabel("Y (m)")
    fig.suptitle(f"Top-Down Corridor Comparison ({vis['density'].capitalize()} Scenario, Reproducing Fig. 4a)",
                 fontsize=12, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_png, dpi=220)
    plt.close(fig)
    print("Saved Fig. 4(a) to:", out_png)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="fixed", choices=["fixed", "random"])
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    res_dir = os.path.join(base, "results")
    csv_path = os.path.join(res_dir, f"table1_{args.mode}.csv")
    df = pd.read_csv(csv_path)

    print(f"\n=== Table I ({args.mode}): Comparison of Corridor Generation Methods ===")
    header = f"{'Density':<8} {'Method':<10} {'Succ':<6} {'Com.Time(ms)':<13} {'Vol(m3)':<10} {'MinR(m)':<9} {'AvgR(m)':<9} {'Cont.':<5}"
    print(header)
    print("-" * len(header))

    rows = []
    for dens in ["sparse", "medium", "dense"]:
        for m in ["Global", "Ours_m6", "Ours_m15"]:
            sub_all = df[(df["density"] == dens) & (df["method"] == m)]
            sub = sub_all[sub_all["success"] == 1]
            if len(sub) == 0:
                continue
            ct = sub["com_time_ms"].mean()
            vol = sub["vol"].mean()
            minr = sub["min_r"].mean()
            avgr = sub["avg_r"].mean()
            print(f"{dens:<8} {m:<10} {len(sub)}/{len(sub_all):<4} {ct:<13.2f} {vol:<10.2f} {minr:<9.2f} {avgr:<9.2f} ✓")
            rows.append({
                "density": dens, "method": m,
                "succ": f"{len(sub)}/{len(sub_all)}",
                "com_time_ms": round(ct, 2),
                "vol_m3": round(vol, 2),
                "min_r_m": round(minr, 2),
                "avg_r_m": round(avgr, 2),
                "cont": "yes",
            })

    out_summary = os.path.join(res_dir, f"table1_{args.mode}_summary.csv")
    pd.DataFrame(rows).to_csv(out_summary, index=False)
    print("\nSaved Table I summary to:", out_summary)

    suffix = "" if args.mode == "fixed" else "_random"
    for dens in ["dense", "medium"]:
        vis_json = os.path.join(res_dir, f"fig4a_{dens}{suffix}.json")
        out_png = os.path.join(res_dir, f"fig4a_{dens}_{args.mode}.png")
        plot_fig4a(vis_json, out_png)


if __name__ == "__main__":
    main()
