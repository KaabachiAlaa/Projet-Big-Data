import glob, pandas as pd
r = pd.read_csv("results/benchmarks_ami/runs.csv")
print("columns:", list(r.columns))
r = r[r.campaign == "q1_files"].copy()
m = r.run_id.str.extract(r"-(?P<meth>B0par|B0|spark)-s(?P<files>\d+)-")
r["meth"] = m["meth"]
r["files"] = m["files"].astype(int)
print(r.status.value_counts(dropna=False))
print(r.equivalence.value_counts(dropna=False))
print(r.groupby(["files", "meth"]).rep.nunique().unstack("meth"))   # expect 3 everywhere

g = r.groupby(["files", "meth"]).duration_s
t = g.median().unstack(); mn = g.min().unstack(); mx = g.max().unstack()
n_all = len(glob.glob("data/**/*.flac", recursive=True))
print("flac files found under data/:", n_all)
t.insert(0, "n_files", [n_all if f == 0 else f for f in t.index])
t["B0/B0par"] = t.B0 / t.B0par
t["B0/spark"] = t.B0 / t.spark
t["spark/B0par"] = t.spark / t.B0par
t["eff_B0par"] = t["B0/B0par"] / 4
t["eff_spark"] = t["B0/spark"] / 4
t["spark_s_per_file"] = t.spark / t.n_files
print(t.sort_values("n_files").round(2).to_string())
print("\nspread (max-min)/median, spark:")
print(((mx.spark - mn.spark) / t.spark).round(3))
t.to_csv("results/benchmarks_ami/q1_files_summary.csv")
