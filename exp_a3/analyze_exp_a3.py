#!/usr/bin/env python3
"""
创新点 A3（融合体积-瓶颈半径-时间-拓扑迟滞的多准则走廊选优）统计与绘图脚本。

功能：
  1. 汇总静态多拓扑配对决策实验（Baseline vs A3_Full 的瓶颈半径、体积、SOCP 时间与决策变化率）；
  2. 绘制静态候选拓扑决策对比俯视图（标出所有候选拓扑走廊以及 Baseline 与 A3 各自选中项）；
  3. 汇总闭环消融实验（baseline / bottleneck / hysteresis / full）并生成多指标柱状对比图
     （安全间隙 Clr、瓶颈半径 SelMinR、拓扑跳变次数 TopoSwitches、飞行时间与控制平滑度）。
"""
import argparse
import glob
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon


CL_ORDER = ["baseline", "bottleneck", "hysteresis", "full"]
CL_LABELS = {
    "baseline":   "Baseline (MaxVol)",
    "bottleneck": "A3-Bottleneck",
    "hysteresis": "A3-Hysteresis",
    "full":       "A3-Full",
}
CL_COLORS = {
    "baseline":   "#4c72b0",
    "bottleneck": "#55a868",
    "hysteresis": "#dd8452",
    "full":       "#c44e52",
}


def analyze_static(res_dir, mode):
    csv_path = os.path.join(res_dir, f"a3_static_{mode}.csv")
    if not os.path.exists(csv_path):
        print(f"[INFO] Static CSV not found, skipping: {csv_path}")
        return
    df = pd.read_csv(csv_path)

    print(f"\n=== [A3 Static Multi-Topology Selection ({mode})] ===")
    header = f"{'Density':<8} {'Method':<10} {'Trials':<7} {'SelMinR(m)':<11} {'SelAvgR(m)':<11} {'SelVol(m3)':<11} {'SOCP_T(s)':<10} {'DiffRate(%)':<11}"
    print(header)
    print("-" * len(header))

    rows = []
    for dens in ["sparse", "medium", "dense"]:
        for m in ["Baseline", "A3_Full"]:
            sub = df[(df["density"] == dens) & (df["method"] == m) & (df["success"] == 1)]
            if len(sub) == 0:
                continue
            minr = sub["sel_min_r"].mean()
            avgr = sub["sel_avg_r"].mean()
            vol  = sub["sel_vol"].mean()
            st   = sub["sel_socp_time"].mean()
            diff_rate = sub["choice_differs"].mean() * 100.0
            print(f"{dens:<8} {m:<10} {len(sub):<7} {minr:<11.3f} {avgr:<11.3f} {vol:<11.2f} {st:<10.2f} {diff_rate:<11.1f}")
            rows.append({
                "density": dens, "method": m, "trials": len(sub),
                "sel_min_r_m": round(minr, 3), "sel_avg_r_m": round(avgr, 3),
                "sel_vol_m3": round(vol, 2), "sel_socp_time_s": round(st, 2),
                "diff_rate_pct": round(diff_rate, 1),
            })

    out_sum = os.path.join(res_dir, f"a3_static_{mode}_summary.csv")
    pd.DataFrame(rows).to_csv(out_sum, index=False)
    print("Saved A3 static summary ->", out_sum)

    for dens in ["medium", "dense"]:
        vj = os.path.join(res_dir, f"a3_vis_{dens}_{mode}.json")
        if os.path.exists(vj):
            plot_decision_vis(vj, os.path.join(res_dir, f"fig_a3_decision_{dens}_{mode}.png"))


def plot_decision_vis(vis_json, out_png):
    vis = json.load(open(vis_json, encoding="utf-8"))
    map_data = json.load(open(vis["map_file"], encoding="utf-8"))
    cands = vis.get("candidates", [])
    if not cands:
        return

    base_id = vis["chosen_base_idx"]
    a3_id   = vis["chosen_a3_idx"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharex=True, sharey=True)
    titles = [
        ("Baseline (Max Volume)", base_id, "#4c72b0"),
        ("A3-Full (Multi-Criteria)", a3_id, "#c44e52"),
    ]
    for ax, (title, chosen_id, hi_color) in zip(axes, titles):
        for obs in map_data["obstacles"]:
            if obs["type"] == "cylinder":
                ax.add_patch(Circle((obs["x"], obs["y"]), obs["radius"],
                                    facecolor="#444444", edgecolor="#222222", alpha=0.65, linewidth=0.5))
            elif obs["type"] == "circle":
                ang = np.linspace(0, 2 * np.pi, 32)
                ly = obs["radius1"] * np.cos(ang)
                ct, st = np.cos(obs["theta"]), np.sin(obs["theta"])
                ax.plot(-st * ly + obs["x"], ct * ly + obs["y"], color="#666666", linewidth=1.6, alpha=0.7)

        chosen_info = ""
        for c in cands:
            pts = np.array(c["path"])
            is_chosen = (c["orig_idx"] == chosen_id)
            if is_chosen:
                for ring in c["rings"]:
                    rp = np.array(ring)
                    ax.add_patch(Polygon(rp[:, :2], closed=True, facecolor=hi_color, edgecolor=hi_color,
                                         alpha=0.16, linewidth=0.6))
                ax.plot(pts[:, 0], pts[:, 1], color=hi_color, linewidth=2.4, label="Selected Path", zorder=4)
                chosen_info = f"Vol={c['vol']:.1f} m$^3$, MinR={c['min_r']:.2f} m, T={c['socp_time']:.2f} s"
            else:
                ax.plot(pts[:, 0], pts[:, 1], color="#888888", linestyle="--", linewidth=1.2, alpha=0.75)

        ax.set_title(f"{title}\n{chosen_info}", fontsize=10)
        ax.set_xlim(-15, 15)
        ax.set_ylim(-7.5, 7.5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (m)")
        ax.grid(True, linestyle="--", alpha=0.3)

    axes[0].set_ylabel("Y (m)")
    fig.suptitle(f"A3 Multi-Topology Corridor Selection Comparison ({vis['density'].capitalize()})", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_png, dpi=220)
    plt.close(fig)
    print("Saved A3 decision comparison figure ->", out_png)


def analyze_closedloop(res_dir):
    for raw_csv in sorted(glob.glob(os.path.join(res_dir, "a3_closedloop_*_raw.csv"))):
        df = pd.read_csv(raw_csv)
        tag = os.path.basename(raw_csv).replace("_raw.csv", "")
        print(f"\n=== [A3 Closed-Loop Ablation: {tag}] ===")
        header = (f"{'Scenario':<8} {'Method':<11} {'Succ':<6} {'Flight(s)':<13} {'AvgSpd':<10} "
                  f"{'Clr(m)':<8} {'SelMinR':<8} {'TopoSw':<7} {'Len(m)':<8} {'duRMS':<8} {'Com(ms)':<8}")
        print(header)
        print("-" * len(header))

        rows = []
        for sc in ["sparse", "medium", "dense"]:
            for m in CL_ORDER:
                sub_all = df[(df["scenario"] == sc) & (df["method"] == m)]
                sub = sub_all[(sub_all["success"] == 1) & (sub_all["clearance"] > 0.0)]
                if len(sub) == 0:
                    continue
                ft_m, ft_s = sub["flight_time"].mean(), sub["flight_time"].std(ddof=0)
                sp_m = sub["avg_speed"].mean()
                clr_m = sub["clearance"].mean()
                minr_m = sub["avg_sel_min_r"].mean()
                sw_m = sub["topo_switches"].mean()
                len_m = sub["path_length"].mean()
                du_m = sub["ctrl_smoothness"].mean()
                com_m = sub["com_time_ms"].mean()
                print(f"{sc:<8} {m:<11} {len(sub)}/{len(sub_all):<4} {ft_m:.2f}±{ft_s:<7.2f} {sp_m:<10.2f} "
                      f"{clr_m:<8.3f} {minr_m:<8.3f} {sw_m:<7.2f} {len_m:<8.2f} {du_m:<8.4f} {com_m:<8.2f}")
                rows.append({
                    "scenario": sc, "method": m, "succ": f"{len(sub)}/{len(sub_all)}",
                    "flight_time_s": round(ft_m, 2), "flight_time_std": round(ft_s, 2),
                    "avg_speed_ms": round(sp_m, 2), "clearance_m": round(clr_m, 3),
                    "avg_sel_min_r_m": round(minr_m, 3), "topo_switches": round(sw_m, 2),
                    "path_length_m": round(len_m, 2), "ctrl_smoothness": round(du_m, 4),
                    "com_time_ms": round(com_m, 2),
                })

        sdf = pd.DataFrame(rows)
        out_sum = os.path.join(res_dir, f"{tag}_summary.csv")
        sdf.to_csv(out_sum, index=False)
        print("Saved A3 closed-loop summary ->", out_sum)

        if sdf.empty:
            continue

        # 绘制 A3 闭环消融 4 联对比柱状图
        fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.0))
        scenarios = ["sparse", "medium", "dense"]
        x = np.arange(len(scenarios))
        w = 0.19
        panels = [
            ("clearance_m",     "Min Clearance (m)",       "Flight Safety Clearance (Higher is Better)"),
            ("avg_sel_min_r_m", "Selected MinR (m)",       "Selected Bottleneck Radius (Higher is Better)"),
            ("topo_switches",   "Topo Switches / Flight",  "Topological Chattering (Lower is Better)"),
            ("flight_time_s",   "Flight Time (s)",         "Total Flight Time (Lower is Better)"),
        ]
        for ax, (col, ylabel, title) in zip(axes, panels):
            for idx, m in enumerate(CL_ORDER):
                vals = []
                for sc in scenarios:
                    r = sdf[(sdf["scenario"] == sc) & (sdf["method"] == m)]
                    vals.append(float(r[col].iloc[0]) if len(r) else 0.0)
                bars = ax.bar(x + (idx - 1.5) * w, vals, w, label=CL_LABELS[m], color=CL_COLORS[m], alpha=0.9)
                for b in bars:
                    h = b.get_height()
                    ax.text(b.get_x() + b.get_width() / 2.0, h, f"{h:.2f}",
                            ha="center", va="bottom", fontsize=7.0)
            ax.set_xticks(x)
            ax.set_xticklabels([s.capitalize() for s in scenarios])
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=9.5)
            ax.grid(True, axis="y", linestyle="--", alpha=0.35)

        axes[0].legend(loc="upper right", fontsize=7.8)
        fig.suptitle(f"Innovation A3 Closed-Loop Ablation ({tag})", fontsize=12, y=0.99)
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out_png = os.path.join(res_dir, f"fig_{tag}_ablation.png")
        plt.savefig(out_png, dpi=220)
        plt.close(fig)
        print("Saved A3 closed-loop bar chart ->", out_png)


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
