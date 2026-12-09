import pandas as pd
import matplotlib.pyplot as plt

seg = pd.read_csv("bench_segments.csv")
deg = pd.read_csv("bench_degree.csv")

fig, axes = plt.subplots(2, 1, figsize=(6, 7))

# 上图：Number of Segments
axes[0].plot(seg["m"], seg["mosek_ms"], "o-", label="MOSEK (SDP)")
axes[0].plot(seg["m"], seg["lbfgs_ms"], "s-", label="L-BFGS (ours)")
axes[0].set_xlabel("Number of Segments")
axes[0].set_ylabel("Computation Time (ms)")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.4)

# 下图：Polynomial Degree
axes[1].plot(deg["degree"], deg["mosek_ms"], "o-", label="MOSEK (SDP)")
axes[1].plot(deg["degree"], deg["lbfgs_ms"], "s-", label="L-BFGS (ours)")
axes[1].set_xlabel("Polynomial Degree")
axes[1].set_ylabel("Computation Time (ms)")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("fig4b_reproduction.png", dpi=200)
plt.show()
