import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
g = pd.read_csv("results/benchmarks_ami/q2_files_summary.csv")
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for P, d in g.groupby("P"):
    d = d.sort_values("p")
    ax[0].errorbar(d.p, d.median_s, yerr=[d.median_s - d.min_s, d.max_s - d.median_s], marker="o", capsize=3, label=f"P={P}")
    ax[1].plot(d.p, d.efficiency, marker="o", label=f"P={P}")
    ax[2].plot(d.p, d.cost_node_s, marker="o", label=f"P={P}")
ax[0].set(xlabel="local cores p", ylabel="duration (s, median, min-max)", title="16 files: duration vs p (n = 3 runs)")
ax[1].set(xlabel="local cores p", ylabel="efficiency S(p)/p", title="Efficiency vs p")
ax[2].set(xlabel="local cores p", ylabel="cost p x T (core-seconds)", title="Cost vs p")
for a in ax: a.grid(alpha=.3); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig("results/benchmarks_ami/fig_q2_files.png", dpi=150)
