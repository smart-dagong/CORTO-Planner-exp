#!/usr/bin/env python3
"""
创新点 A2（对数行列式体积代理目标 + 间隙引导热初始化）实验统计与高清绘图脚本。

功能：
  1. 汇总静态走廊配对消融实验结果（Baseline / A2_Init / A2_LogDet / A2_Full，含 m=6 & m=15）；
  2. 生成论文级对比柱状图（体积 Vol、L-BFGS 求解耗时 solve_ms、迭代次数 iters、最小半径 MinR）；
  3. 生成俯视走廊截面叠加对比图（Baseline vs A2_Full）；
  4. 若存在闭环飞行汇总 CSV，自动输出闭环对比表与速度/间隙曲线。
"""
import argparse
import json
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon


METHODS_ORDER = ["Baseline", "A2_Init", "A2_LogDet", "A2_Full"]
METHOD_COLORS = {
    "Baseline":  "#4c72b0",
    "A2_Init":   "#55a868",
    "A2_LogDet": "#dd8452",
    "A2_Full":   "#c44e52",
}


def analyze_static(res_dir, mode):
    csv_path = os.path.join(res_dir, f"a2_static_{mode}.csv")
    if not os.path.exists(csv_path):
        print(f"[INFO] Static CSV not found, skipping: {csv_path}")
        return
    df = pd.read_csv(csv_path)

    print(f"\n=== [A2 Static Ablation ({mode})] Corridor Volume, Radius & Solver Efficiency ===")
    header = (f"{'Density':<8} {'m':<3} {'Method':<10} {'Succ':<6} "
              f"{'Solve(ms)':<10} {'Iters':<7} {'Vol(m3)':<10} {'MinR(m)':<8} {'AvgR(m)':<8} {'Viol(%)':<8}")
    print(header)
    print("-" * len(header))

    rows = []
    for dens in ["sparse", "medium", "dense"]:
        for m_seg in [6, 15]:
            base_sub = df[(df["density"] == dens) & (df["m_segments"] == m_seg)
                          & (df["method"] == "Baseline") & (df["success"] == 1)]
            base_vol = base_sub["vol"].mean() if len(base_sub) else np.nan
            base_ms  = base_sub["solve_ms"].mean() if len(base_sub) else np.nan

            for method in METHODS_ORDER:
                sub_all = df[(df["density"] == dens) & (df["m_segments"] == m_seg) & (df["method"] == method)]
                sub = sub_all[sub_all["success"] == 1]
                if len(sub) == 0:
                    continue
                solve_ms = sub["solve_ms"].mean()
                iters    = sub["iters"].mean()
                vol      = sub["vol"].mean()
                min_r    = sub["min_r"].mean()
                avg_r    = sub["avg_r"].mean()
                viol_pct = sub["viol_rate"].mean() * 100.0
                vol_gain = ((vol - base_vol) / base_vol * 100.0) if np.isfinite(base_vol) and base_vol > 0 else 0.0
                spd_gain = ((base_ms - solve_ms) / base_ms * 100.0) if np.isfinite(base_ms) and base_ms > 0 else 0.0

                print(f"{dens:<8} {m_seg:<3} {method:<10} {len(sub)}/{len(sub_all):<4} "
                      f"{solve_ms:<10.2f} {iters:<7.1f} {vol:<10.2f} {min_r:<8.3f} {avg_r:<8.3f} {viol_pct:<8.2f}")
                rows.append({
                    "density": dens, "m_segments": m_seg, "method": method,
                    "succ": f"{len(sub)}/{len(sub_all)}",
                    "solve_ms": round(solve_ms, 2),
                    "speedup_pct": round(spd_gain, 1),
                    "iters": round(iters, 1),
                    "vol_m3": round(vol, 2),
                    "vol_gain_pct": round(vol_gain, 1),
                    "min_r_m": round(min_r, 3),
                    "avg_r_m": round(avg_r, 3),
                    "viol_pct": round(viol_pct, 2),
                })

    summary_csv = os.path.join(res_dir, f"a2_static_{mode}_summary.csv")
    sdf = pd.DataFrame(rows)
    sdf.to_csv(summary_csv, index=False)
    print("Saved A2 static summary ->", summary_csv)

    # 绘制 A2 消融核心对比图（Vol + Solve Time + Iters）
    for m_seg in [6, 15]:
        sub_m = sdf[sdf["m_segments"] == m_seg]
        if sub_m.empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
        densities = ["sparse", "medium", "dense"]
        x = np.arange(len(densities))
        width = 0.19

        metrics = [
            ("vol_m3",   "Corridor Volume (m$^3$)",  "Corridor Volume (Higher is Better)"),
            ("solve_ms", "L-BFGS Solve Time (ms)",   "Solver Time (Lower is Better)"),
            ("iters",    "L-BFGS Iterations",        "Convergence Iterations (Lower is Better)"),
        ]
        for ax, (col, ylabel, title) in zip(axes, metrics):
            for idx, method in enumerate(METHODS_ORDER):
                vals = []
                for d in densities:
                    r = sub_m[(sub_m["density"] == d) & (sub_m["method"] == method)]
                    vals.append(float(r[col].iloc[0]) if len(r) else 0.0)
                offset = (idx - 1.5) * width
                bars = ax.bar(x + offset, vals, width, label=method, color=METHOD_COLORS[method], alpha=0.9)
                for b in bars:
                    h = b.get_height()
                    ax.text(b.get_x() + b.get_width() / 2.0, h, f"{h:.1f}",
                            ha="center", va="bottom", fontsize=7.5)
            ax.set_xticks(x)
            ax.set_xticklabels([d.capitalize() for d in densities])
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=10.5)
            ax.grid(True, axis="y", linestyle="--", alpha=0.35)

        axes[0].legend(loc="upper right", fontsize=8.5)
        fig.suptitle(f"Innovation A2 Ablation Study (m = {m_seg}, {mode})", fontsize=12.5, y=0.99)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        out_png = os.path.join(res_dir, f"fig_a2_ablation_m{m_seg}_{mode}.png")
        plt.savefig(out_png, dpi=220)
        plt.close(fig)
        print("Saved A2 ablation bar chart ->", out_png)

    # 绘制俯视走廊对比图（Baseline vs A2_Full）
    for dens in ["medium", "dense"]:
        vis_json = os.path.join(res_dir, f"a2_vis_{dens}_{mode}.json")
        if os.path.exists(vis_json):
            plot_topdown(vis_json, os.path.join(res_dir, f"fig_a2_corridor_{dens}_{mode}.png"))


def plot_topdown(vis_json, out_png):
    vis = json.load(open(vis_json, encoding="utf-8"))
    map_data = json.load(open(vis["map_file"], encoding="utf-8"))
    ref_pts = np.array(vis["ref_path"])

    panels = [
        ("Baseline_m6",  "Baseline (m=6)",  "#4c72b0"),
        ("A2_Full_m6",   "A2_Full (m=6)",   "#c44e52"),
        ("Baseline_m15", "Baseline (m=15)", "#4c72b0"),
        ("A2_Full_m15",  "A2_Full (m=15)",  "#c44e52"),
    ]
    avail = [p for p in panels if p[0] in vis["corridors"]]
    if not avail:
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, (key, title, color) in zip(axes, avail):
        cor = vis["corridors"][key]
        for obs in map_data["obstacles"]:
            if obs["type"] == "cylinder":
                ax.add_patch(Circle((obs["x"], obs["y"]), obs["radius"],
                                    facecolor="#444444", edgecolor="#222222", alpha=0.65, linewidth=0.5))
            elif obs["type"] == "circle":
                ang = np.linspace(0, 2 * np.pi, 32)
                ly = obs["radius1"] * np.cos(ang)
                ct, st = np.cos(obs["theta"]), np.sin(obs["theta"])
                ax.plot(-st * ly + obs["x"], ct * ly + obs["y"], color="#666666", linewidth=1.6, alpha=0.7)
        for ring in cor["rings"]:
            pts = np.array(ring)
            ax.add_patch(Polygon(pts[:, :2], closed=True, facecolor=color, edgecolor=color,
                                 alpha=0.14, linewidth=0.6))
        ax.plot(ref_pts[:, 0], ref_pts[:, 1], color="#cc0000", linewidth=1.8)
        ax.set_title(f"{title} | Vol={cor['vol']:.1f} m$^3$, AvgR={cor['avg_r']:.2f} m, "
                     f"Solve={cor['solve_ms']:.2f} ms ({cor['iters']} iters)", fontsize=9.5)
        ax.set_xlim(-15, 15)
        ax.set_ylim(-7.5, 7.5)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(f"A2 Corridor Comparison: Baseline vs A2_Full ({vis['density'].capitalize()})", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_png, dpi=220)
    plt.close(fig)
    print("Saved A2 top-down corridor figure ->", out_png)


def analyze_closedloop(res_dir):
    for raw_csv in sorted(glob.glob(os.path.join(res_dir, "a2_closedloop_*_raw.csv"))):
        df = pd.read_csv(raw_csv)
        tag = os.path.basename(raw_csv).replace("_raw.csv", "")
        print(f"\n=== [A2 Closed-Loop: {tag}] ===")
        header = (f"{'Scenario':<8} {'Method':<10} {'Succ':<6} {'Flight(s)':<13} {'AvgSpd':<11} "
                  f"{'Clr(m)':<8} {'Com(ms)':<8} {'CorMs':<8} {'Iters':<7} {'Vol(m3)':<8}")
        print(header)
        print("-" * len(header))
        rows = []
        for sc in ["sparse", "medium", "dense"]:
            for m in ["baseline", "full"]:
                sub_all = df[(df["scenario"] == sc) & (df["method"] == m)]
                sub = sub_all[(sub_all["success"] == 1) & (sub_all["clearance"] > 0.0)]
                if len(sub) == 0:
                    continue
                ft_m, ft_s = sub["flight_time"].mean(), sub["flight_time"].std(ddof=0)
                sp_m, sp_s = sub["avg_speed"].mean(), sub["avg_speed"].std(ddof=0)
                print(f"{sc:<8} {m:<10} {len(sub)}/{len(sub_all):<4} {ft_m:.2f}±{ft_s:<7.2f} "
                      f"{sp_m:.2f}±{sp_s:<5.2f} {sub['clearance'].mean():<8.3f} "
                      f"{sub['com_time_ms'].mean():<8.2f} {sub['avg_cor_solve_ms'].mean():<8.2f} "
                      f"{sub['avg_cor_iters'].mean():<7.1f} {sub['avg_cor_vol'].mean():<8.2f}")
                rows.append({
                    "scenario": sc, "method": m, "succ": f"{len(sub)}/{len(sub_all)}",
                    "flight_time_s": round(ft_m, 2), "flight_time_std": round(ft_s, 2),
                    "avg_speed_ms": round(sp_m, 2), "clearance_m": round(sub["clearance"].mean(), 3),
                    "com_time_ms": round(sub["com_time_ms"].mean(), 2),
                    "avg_cor_solve_ms": round(sub["avg_cor_solve_ms"].mean(), 2),
                    "avg_cor_iters": round(sub["avg_cor_iters"].mean(), 1),
                    "avg_cor_vol": round(sub["avg_cor_vol"].mean(), 2),
                })
        out_sum = os.path.join(res_dir, f"{tag}_summary.csv")
        pd.DataFrame(rows).to_csv(out_sum, index=False)
        print("Saved closed-loop summary ->", out_sum)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="fixed", choices=["fixed", "random"])
    args = parser.parse_args()
    base = os.path.dirname(os.path.abspath(__file__))
    res_dir = os.path.join(base, "results")
    analyze_static(res_dir, args.mode)
    analyze_closedloop(res_dir)


if __name__ == "__main__":
    main()
