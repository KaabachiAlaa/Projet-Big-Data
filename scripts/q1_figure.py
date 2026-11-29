import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
n_all = len(pd.read_csv("manifests/ukdale_files.csv"))
r = pd.read_csv("results/benchmarks_ami/runs.csv")
r = r[r.campaign == "q1_files"].copy()
m = r.run_id.str.extract(r"-(B0par|B0|spark)-s(\d+)-")
r["meth"] = m[0]
r["files"] = m[1].astype(int).replace(0, n_all)
g = r.groupby(["meth", "files"]).duration_s.agg(["median", "min", "max"]).reset_index()
lab = {"B0": "B0 (1 process)", "B0par": "B0par (4 processes)", "spark": "Spark local[4], P=16, w=60"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for k, d in g.groupby("meth"):
    d = d.sort_values("files")
    ax[0].errorbar(d.files, d["median"], yerr=[d["median"] - d["min"], d["max"] - d["median"]],
                   marker="o", capsize=3, label=lab[k])
    ax[1].plot(d.files, d["median"] / d.files, marker="o", label=lab[k])
ax[0].set(xscale="log", yscale="log", xlabel="hourly FLAC files (log)", ylabel="duration (s, median, min-max)",
          title="Duration vs volume (n = 3 runs)")
ax[1].set(xscale="log", xlabel="hourly FLAC files (log)", ylabel="seconds per file",
          title="Fixed cost amortization (n = 3 runs)")
for a in ax: a.grid(alpha=.3); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig("results/benchmarks_ami/fig_q1_files.png", dpi=150)
