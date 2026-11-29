import json, os, pandas as pd
base = "results/benchmarks_ami"
r = pd.read_csv(f"{base}/runs.csv")
r = r[r.campaign == "q2_files"].copy()
r["meth"] = r.run_id.str.extract(r"-(B0par|B0|spark_aqe|spark)-s")[0]
print(r.groupby("meth").status.value_counts())
print(r.groupby("meth").equivalence.value_counts())
def cpu(run_id):
    f = f"{base}/runs/{run_id}/ukdale_spark_diagnostics.json"
    return json.load(open(f))["io_metrics"]["executor_run_s"] if os.path.exists(f) else float("nan")
s = r[r.meth == "spark"].copy()
s["executor_run_s"] = s.run_id.map(cpu)
g = s.groupby(["P", "p"]).agg(n=("duration_s", "count"), median_s=("duration_s", "median"),
                              min_s=("duration_s", "min"), max_s=("duration_s", "max"),
                              cpu_s=("executor_run_s", "median"),
                              shuffle_mb=("shuffle_read_mb", "median"), tasks=("tasks_total", "median")).reset_index()
t1 = g[g.p == 1].set_index("P").median_s
g["speedup"] = g.apply(lambda x: t1[x.P] / x.median_s, axis=1)
g["efficiency"] = g.speedup / g.p
g["cost_node_s"] = g.p * g.median_s
print(g.round(2).to_string(index=False))
b = r[r.meth == "B0"].duration_s
print("\nB0 (1 process) median/min/max:", round(b.median(), 1), round(b.min(), 1), round(b.max(), 1))
g.to_csv(f"{base}/q2_files_summary.csv", index=False)
