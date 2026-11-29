import numpy as np, pandas as pd
base = "results/benchmarks_ami"
m = pd.read_csv("manifests/ukdale_files.csv").sort_values("file").reset_index(drop=True)
cum = m.bytes.cumsum(); N = len(m)
print("files:", N, "| total MB:", round(cum.iloc[-1] / 1e6), "| MB per file min/median/max:",
      round(m.bytes.min() / 1e6, 1), round(m.bytes.median() / 1e6, 1), round(m.bytes.max() / 1e6, 1))
for a, b in ((0, 32), (32, N)):
    print(f"files {a+1}-{b}: mean MB per file", round(m.bytes[a:b].mean() / 1e6, 2))
r = pd.read_csv(f"{base}/runs.csv"); r = r[r.campaign == "q1_files"].copy()
x = r.run_id.str.extract(r"-(B0par|B0|spark)-s(\d+)-")
r["meth"] = x[0]; r["files"] = x[1].astype(int).replace(0, N)
g = r.groupby(["files", "meth"]).duration_s
t = g.median().unstack()
print("\nrelative spread (max-min)/median:"); print(((g.max().unstack() - g.min().unstack()) / t).round(3).to_string())
t["MB"] = [cum.iloc[n - 1] / 1e6 for n in t.index]
for k in ("B0", "B0par", "spark"):
    t[k + "_s_per_100MB"] = t[k] / t.MB * 100
print(); print(t.round(2).to_string())
