import glob, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

base = os.path.expanduser("~/corto_ws/exp2")
df = pd.read_csv(os.path.join(base, "results/summary.csv"))

# 1. 输出 Table II（仅统计成功到达目标的运行）
ok = df[df["success"] == 1]
print("\n=== Table II: Planning Performance Under Different Corridors ===")
print(f"{'Scenario':<8} {'Method':<10} {'Succ':<5} {'Flight(s)':<10} {'AvgSpd(m/s)':<12} {'Clr(m)':<8} {'Com(ms)':<8}")
for sc in ["sparse", "medium", "dense"]:
    for m in ["Global", "Ours_m6", "Ours_m15"]:
        sub_all = df[(df["scenario"] == sc) & (df["method"] == m)]
        sub = ok[(ok["scenario"] == sc) & (ok["method"] == m)]
        if len(sub) == 0:
            print(f"{sc:<8} {m:<10} 0/{len(sub_all)}")
            continue
        print(f"{sc:<8} {m:<10} {len(sub)}/{len(sub_all):<3} "
              f"{sub['flight_time'].mean():<10.2f} "
              f"{sub['avg_speed'].mean():<12.2f} "
              f"{sub['clearance'].mean():<8.2f} "
              f"{sub['com_time_ms'].mean():<8.2f}")

# 2. 绘制 Fig. 5（Dense 场景速度均值 + 标准差阴影）
plt.figure(figsize=(7, 4.5))
styles = [
    ("Global",   "Global",     "#1f77b4"),
    ("Ours_m6",  "Ours (m=6)", "#2ca02c"),
    ("Ours_m15", "Ours (m=15)","#d95f02"),
]

t_grid = np.arange(0.0, 9.0, 0.05)  # 与 dt=0.05 对齐
for key, label, color in styles:
    curves = []
    for path in sorted(glob.glob(os.path.join(base, f"logs/dense_{key}_*.csv"))):
        tdf = pd.read_csv(path)
        if len(tdf) < 5:
            continue
        # 到达终点后速度补 0，对齐到统一时间轴
        sp = np.interp(t_grid, tdf["time"].values, tdf["speed"].values, right=0.0)
        curves.append(sp)
    if not curves:
        continue
    arr = np.vstack(curves)
    mean, std = arr.mean(axis=0), arr.std(axis=0)
    plt.plot(t_grid, mean, label=label, color=color, linewidth=2.0)
    plt.fill_between(t_grid, np.maximum(mean - std, 0), mean + std, color=color, alpha=0.2)

plt.xlabel("Time (s)")
plt.ylabel("Speed (m/s)")
plt.title("Velocity in Dense Scenario (Reproducing Fig. 5)")
plt.xlim(0, 8.5)
plt.ylim(0, 6.2)
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
out_fig = os.path.join(base, "results/fig5_dense_speed.png")
plt.savefig(out_fig, dpi=200)
print("\nSaved Fig. 5 to:", out_fig)
