import json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

base = os.path.expanduser("~/corto_ws/exp3")
df = pd.read_csv(os.path.join(base, "results/summary.csv"))

# 若存在外部 baseline 汇总（可选：放入 results/baselines_summary.csv，同列名），自动合并
ext_csv = os.path.join(base, "results/baselines_summary.csv")
if os.path.exists(ext_csv):
    df = pd.concat([df, pd.read_csv(ext_csv)], ignore_index=True)

# 1. 输出 Table III 格式统计表（均值 ± 标准差）
print("\n=== Table III: Performance Comparison of Planners in Three Scenarios ===")
header = (f"{'Scenario':<8} {'Planner':<9} {'Succ(%)':<8} "
          f"{'Flight time (s)':<16} {'Avg. speed (m/s)':<17} "
          f"{'Clearance (m)':<14} {'Online T (ms)':<13}")
print(header)
print("-" * len(header))

rows = []
planners = list(dict.fromkeys(df["planner"].tolist()))
for sc in ["sparse", "medium", "dense"]:
    for pl in planners:
        sub_all = df[(df["scenario"] == sc) & (df["planner"] == pl)]
        if len(sub_all) == 0:
            continue
        # 成功条件：到达终点且未穿障
        ok = sub_all[(sub_all["success"] == 1) & (sub_all["clearance"] > 0.0)]
        succ_rate = 100.0 * len(ok) / len(sub_all)
        if len(ok) == 0:
            print(f"{sc:<8} {pl:<9} {succ_rate:<8.1f} {'-':<16} {'-':<17} {'-':<14} {'-':<13}")
            continue
        ft_m, ft_s = ok["flight_time"].mean(), ok["flight_time"].std(ddof=0)
        sp_m, sp_s = ok["avg_speed"].mean(), ok["avg_speed"].std(ddof=0)
        clr_m = ok["clearance"].mean()
        t_m = ok["online_t_ms"].mean()
        t_str = f"{t_m:.1f}" if np.isfinite(t_m) and t_m > 0 else "-"
        print(f"{sc:<8} {pl:<9} {succ_rate:<8.1f} "
              f"{ft_m:.2f} ± {ft_s:<9.2f} "
              f"{sp_m:.2f} ± {sp_s:<10.2f} "
              f"{clr_m:<14.2f} {t_str:<13}")
        rows.append({
            "scenario": sc, "planner": pl, "success_pct": round(succ_rate, 1),
            "flight_time": f"{ft_m:.2f} ± {ft_s:.2f}",
            "avg_speed": f"{sp_m:.2f} ± {sp_s:.2f}",
            "clearance_m": round(clr_m, 2),
            "online_t_ms": round(t_m, 1) if t_str != "-" else "-",
        })

out_table = os.path.join(base, "results/table3_summary.csv")
pd.DataFrame(rows).to_csv(out_table, index=False)
print("\nSaved Table III CSV to:", out_table)

# 2. 绘制 Fig. 6 风格图（Medium 场景 3D 障碍物 + 规划器轨迹）
SEED = 0  # 可改成效果最好的一张 medium 地图编号
map_path = os.path.join(base, f"maps/medium_{SEED}.json")
with open(map_path) as f:
    mdata = json.load(f)

fig = plt.figure(figsize=(10, 5.5))
ax = fig.add_subplot(111, projection="3d")

# 绘制障碍物（圆柱 + 圆环）
theta_cyl = np.linspace(0, 2 * np.pi, 14)
z_cyl = np.array([0.0, 3.0])
T_grid, Z_grid = np.meshgrid(theta_cyl, z_cyl)

for obs in mdata["obstacles"]:
    if obs["type"] == "cylinder":
        X = obs["x"] + obs["radius"] * np.cos(T_grid)
        Y = obs["y"] + obs["radius"] * np.sin(T_grid)
        ax.plot_surface(X, Y, Z_grid, color="#444444", alpha=0.35, linewidth=0, shade=True)
    elif obs["type"] == "circle":
        ang = np.linspace(0, 2 * np.pi, 32)
        ly = obs["radius1"] * np.cos(ang)
        lz = obs["radius2"] * np.sin(ang)
        ct, st = np.cos(obs["theta"]), np.sin(obs["theta"])
        wx = -st * ly + obs["x"]
        wy =  ct * ly + obs["y"]
        wz = lz + obs["z"]
        ax.plot(wx, wy, wz, color="#222222", linewidth=2.5, alpha=0.6)

# 绘制各规划器轨迹（颜色严格对齐论文 Fig. 6 图注）
traj_specs = [
    ("EGO",     os.path.join(base, f"baselines/medium_EGO_{SEED}.csv"),     "#1f77b4"),
    ("FAST",    os.path.join(base, f"baselines/medium_FAST_{SEED}.csv"),    "#9467bd"),
    ("GCOPTER", os.path.join(base, f"baselines/medium_GCOPTER_{SEED}.csv"), "#ff7f0e"),
    ("FASTER",  os.path.join(base, f"baselines/medium_FASTER_{SEED}.csv"),  "#2ca02c"),
    ("MPCC",    os.path.join(base, f"baselines/medium_MPCC_{SEED}.csv"),    "#8c564b"),
    ("ours",    os.path.join(base, f"logs/medium_ours_{SEED}.csv"),         "#d62728"),
]

for label, p, color in traj_specs:
    if not os.path.exists(p):
        continue
    tdf = pd.read_csv(p)
    lw = 3.0 if label == "ours" else 2.0
    ax.plot(tdf["x"], tdf["y"], tdf["z"], label=label, color=color, linewidth=lw)

# 标记起点和终点
st_pt, gl_pt = mdata["start"], mdata["goal"]
ax.scatter([st_pt[0]], [st_pt[1]], [st_pt[2]], c="green", s=70, marker="o", label="Start")
ax.scatter([gl_pt[0]], [gl_pt[1]], [gl_pt[2]], c="red",   s=90, marker="*", label="Goal")

ax.set_xlim(-15, 15)
ax.set_ylim(-7.5, 7.5)
ax.set_zlim(0, 3.0)
if hasattr(ax, "set_box_aspect"):
    ax.set_box_aspect([30, 15, 4.5])
else:
    # 兼容 Ubuntu 20.04 默认 matplotlib 3.1.x
    from mpl_toolkits.mplot3d import proj3d
    _orig_proj = ax.get_proj
    ax.get_proj = lambda: np.dot(_orig_proj(), np.diag([1.0, 0.5, 0.25, 1.0]))
ax.view_init(elev=38, azim=-75)
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.set_title(f"Trajectories in Medium Density Environment (medium_{SEED}, Fig. 6 Style)")
ax.legend(loc="upper left", ncol=3, fontsize=8)
plt.tight_layout()

out_fig = os.path.join(base, "results/fig6_medium_trajs.png")
plt.savefig(out_fig, dpi=220)
print("Saved Fig. 6 to:", out_fig)
