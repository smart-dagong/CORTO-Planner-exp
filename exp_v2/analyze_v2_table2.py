#!/usr/bin/env python3
"""
Analyze V2 Table II (Global vs Ours m=6 vs Ours m=15) and plot Fig. 5 (Dense velocity curve).
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="fixed", choices=["fixed", "random"])
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    res_dir = os.path.join(base, "results")
    log_dir = os.path.join(base, f"logs_t2_{args.mode}")
    df = pd.read_csv(os.path.join(res_dir, f"table2_{args.mode}_raw.csv"))

    print(f"\n=== Table II ({args.mode}): Planning Performance Under Different Corridors ===")
    header = f"{'Scenario':<8} {'Method':<10} {'Succ':<6} {'Flight(s)':<14} {'AvgSpd(m/s)':<14} {'Clr(m)':<8} {'Com(ms)':<8}"
    print(header)
    print("-" * len(header))

    rows = []
    for sc in ["sparse", "medium", "dense"]:
        for m in ["Global", "Ours_m6", "Ours_m15"]:
            sub_all = df[(df["scenario"] == sc) & (df["method"] == m)]
            sub = sub_all[(sub_all["success"] == 1) & (sub_all["clearance"] > 0.0)]
            if len(sub) == 0:
                print(f"{sc:<8} {m:<10} 0/{len(sub_all)}")
                continue
            ft_m, ft_s = sub["flight_time"].mean(), sub["flight_time"].std(ddof=0)
            sp_m, sp_s = sub["avg_speed"].mean(), sub["avg_speed"].std(ddof=0)
            clr_m = sub["clearance"].mean()
            com_m = sub["com_time_ms"].mean()
            print(f"{sc:<8} {m:<10} {len(sub)}/{len(sub_all):<4} "
                  f"{ft_m:.2f}±{ft_s:<8.2f} {sp_m:.2f}±{sp_s:<8.2f} {clr_m:<8.2f} {com_m:<8.2f}")
            rows.append({
                "scenario": sc, "method": m,
                "succ": f"{len(sub)}/{len(sub_all)}",
                "flight_time_s": round(ft_m, 2),
                "flight_time_std": round(ft_s, 2),
                "avg_speed_ms": round(sp_m, 2),
                "avg_speed_std": round(sp_s, 2),
                "clearance_m": round(clr_m, 2),
                "com_time_ms": round(com_m, 2),
            })

    out_summary = os.path.join(res_dir, f"table2_{args.mode}_summary.csv")
    pd.DataFrame(rows).to_csv(out_summary, index=False)
    print("\nSaved Table II summary to:", out_summary)

    # Plot Fig. 5 (Dense velocity mean +/- std)
    plt.figure(figsize=(7.2, 4.5))
    styles = [
        ("Global",   "Global",      "#1f77b4"),
        ("Ours_m6",  "Ours (m=6)",  "#2ca02c"),
        ("Ours_m15", "Ours (m=15)", "#d95f02"),
    ]

    # Determine x-range and Narrow Space crossing time band (x in [-3.5, 3.5])
    max_t = 0.0
    narrow_t_starts, narrow_t_ends = [], []
    all_curves = {}
    for key, label, color in styles:
        raw_dfs = []
        for path in sorted(glob.glob(os.path.join(log_dir, f"dense_{key}_*.csv"))):
            tdf = pd.read_csv(path)
            if len(tdf) < 5:
                continue
            if tdf["time"].iloc[-1] >= 24.9:
                continue
            raw_dfs.append(tdf)
            max_t = max(max_t, float(tdf["time"].iloc[-1]))
            in_ns = tdf[(tdf["x"] >= -3.5) & (tdf["x"] <= 3.5)]
            if len(in_ns) > 0:
                narrow_t_starts.append(float(in_ns["time"].iloc[0]))
                narrow_t_ends.append(float(in_ns["time"].iloc[-1]))
        all_curves[key] = raw_dfs

    t_lim = max(7.5, min(12.0, max_t + 0.3))
    t_grid = np.arange(0.0, t_lim, 0.05)

    # Draw Narrow Space grey band in fixed mode (structured bottleneck)
    if args.mode == "fixed" and narrow_t_starts:
        ns_t0 = float(np.median(narrow_t_starts))
        ns_t1 = float(np.median(narrow_t_ends))
        plt.axvspan(ns_t0, ns_t1, color="#cccccc", alpha=0.45, zorder=0)
        plt.text(0.5 * (ns_t0 + ns_t1), 0.55, "Narrow\nSpace",
                 ha="center", va="bottom", fontsize=9.5, color="#333333")

    for key, label, color in styles:
        curves = []
        for tdf in all_curves.get(key, []):
            sp = np.interp(t_grid, tdf["time"].values, tdf["speed"].values, right=0.0)
            curves.append(sp)
        if not curves:
            continue
        arr = np.vstack(curves)
        mean, std = arr.mean(axis=0), arr.std(axis=0)
        plt.plot(t_grid, mean, label=label, color=color, linewidth=2.1)
        plt.fill_between(t_grid, np.maximum(mean - std, 0), mean + std, color=color, alpha=0.18)

    plt.xlabel("Time (s)")
    plt.ylabel("Speed (m/s)")
    plt.title(f"Velocity in Dense Scenario (V2-{args.mode}, Reproducing Fig. 5)")
    plt.xlim(0, t_lim)
    plt.ylim(0, 6.2)
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(loc="upper right")
    plt.tight_layout()
    out_fig = os.path.join(res_dir, f"fig5_dense_speed_v2_{args.mode}.png")
    plt.savefig(out_fig, dpi=220)
    plt.close()
    print("Saved Fig. 5 to:", out_fig)


if __name__ == "__main__":
    main()
