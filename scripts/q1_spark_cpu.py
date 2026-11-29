import json, os, pandas as pd
N_ALL = 141   # set to the real number of files used by s0 (see the 129 vs 141 question)
base = "results/benchmarks_ami"
r = pd.read_csv(f"{base}/runs.csv")
r = r[(r.campaign == "q1_files") & (r.method == "spark")].copy()
r["files"] = r.run_id.str.extract(r"-s(\d+)-")[0].astype(int).replace(0, N_ALL)
rows = []
for _, x in r.iterrows():
    f = f"{base}/runs/{x.run_id}/ukdale_spark_diagnostics.json"
    if os.path.exists(f):
        io = json.load(open(f))["io_metrics"]
        rows.append(dict(files=x.files, p=x.p, duration_s=x.duration_s, executor_run_s=io["executor_run_s"],
                         shuffle_mb=(io["shuffle_read_bytes"] + io["shuffle_write_bytes"]) / 1e6))
d = pd.DataFrame(rows).groupby("files").median()
d["busy_fraction"] = d.executor_run_s / (d.p * d.duration_s)
d["core_s_per_file"] = d.executor_run_s / d.index
print(d.round(2).to_string())
