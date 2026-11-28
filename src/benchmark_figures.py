"""Tableaux et figures du banc J4, à partir de results/benchmarks/runs.csv (mesures brutes inchangées).

Produit dans results/benchmarks/ :
  summary.csv          médiane, minimum, maximum et nombre d'essais par configuration
  speedup.csv          speedup S(p) = T(1)/T(p), efficacité E(p) = S(p)/p et coût p*T, à (volume, P, W) fixés
  essais_echoues.csv   toute exécution en échec, en dépassement de délai ou hors équivalence
  fig_*.png            temps par volume, speedup/efficacité, effet de P, effet du nombre de tâches de lecture

Les durées sont celles du traitement seul (duration_s) ; les durées de soumission sont dans summary.csv.
Usage : python -m src.benchmark_figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import RESULTS_DIR

KEYS = ["campaign", "dataset", "method", "size_s", "p", "P", "block_windows"]


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    ok = runs[(runs["status"] == "ok") & (runs["equivalence"] != "ECART")]
    g = ok.groupby(KEYS, dropna=False)
    out = g.agg(n=("duration_s", "size"), median_s=("duration_s", "median"), min_s=("duration_s", "min"),
                max_s=("duration_s", "max"), median_submit_s=("submit_duration_s", "median"),
                median_rss_mb=("peak_rss_mb", "median"), median_tasks=("tasks_total", "median"),
                windows=("windows", "max")).reset_index()
    return out


def speedup_table(summary: pd.DataFrame) -> pd.DataFrame:
    sp = summary[summary["method"] == "spark"].copy()
    keys = ["campaign", "dataset", "size_s", "P", "block_windows"]
    base = sp[sp["p"] == 1].set_index(keys)["median_s"].rename("t1")
    sp = sp.join(base, on=keys)
    sp = sp[sp["t1"].notna()].copy()
    sp["speedup"] = sp["t1"] / sp["median_s"]
    sp["efficiency"] = sp["speedup"] / sp["p"]
    sp["cost_core_s"] = sp["p"] * sp["median_s"]
    return sp[keys + ["p", "n", "median_s", "t1", "speedup", "efficiency", "cost_core_s"]]


def _plot(summary: pd.DataFrame, sp: pd.DataFrame, outdir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []
    # 1. temps par volume et méthode
    d = summary[summary["campaign"].isin(["pilot", "ukdale_grid"]) & (summary["dataset"] == "ukdale")]
    if not d.empty:
        d = d.copy()
        d["size"] = d["size_s"].replace(0, d["windows"].max())
        fig, ax = plt.subplots(figsize=(6.4, 4))
        b0 = d[d["method"] == "B0"].groupby("size")["median_s"].median()
        if not b0.empty:
            ax.plot(b0.index, b0.values, "o-", label="B0 Python (1 fil)")
        for p, gp in d[d["method"] == "spark"].groupby("p"):
            m = gp.groupby("size")["median_s"].min()  # meilleure P pour ce p, voir summary.csv pour le détail
            ax.plot(m.index, m.values, "s--", label=f"Spark local[{p}] (meilleure P)")
        ax.set_xlabel("volume traité (secondes de signal = fenêtres)")
        ax.set_ylabel("durée du traitement (s, médiane)")
        ax.set_title("UK-DALE, traitement A : durée selon le volume")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "fig_temps_par_volume.png", dpi=160)
        plt.close(fig)
        made.append("fig_temps_par_volume.png")
    # 2. speedup et efficacité
    s = sp[sp["campaign"] == "ukdale_grid"]
    if not s.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        for (size, P), gp in s.groupby(["size_s", "P"]):
            gp = gp.sort_values("p")
            lab = f"V={'complet' if size == 0 else size}, P={P}"
            axes[0].plot(gp["p"], gp["speedup"], "o-", label=lab)
            axes[1].plot(gp["p"], gp["efficiency"], "o-", label=lab)
        axes[0].plot([1, 4], [1, 4], "k:", label="idéal")
        axes[0].set_ylabel("speedup T(1)/T(p)")
        axes[1].set_ylabel("efficacité S(p)/p")
        for a in axes:
            a.set_xlabel("p (cœurs locaux)")
            a.grid(alpha=0.3)
        axes[0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(outdir / "fig_speedup_efficacite.png", dpi=160)
        plt.close(fig)
        made.append("fig_speedup_efficacite.png")
        # 3. effet de P
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for (size, p), gp in summary[(summary["campaign"] == "ukdale_grid") & (summary["method"] == "spark")] \
                .groupby(["size_s", "p"]):
            gp = gp.sort_values("P")
            ax.plot(gp["P"], gp["median_s"], "o-", label=f"V={'complet' if size == 0 else size}, p={p}")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("partitions de shuffle P")
        ax.set_ylabel("durée (s, médiane)")
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "fig_effet_P.png", dpi=160)
        plt.close(fig)
        made.append("fig_effet_P.png")
    # 4. effet du nombre de tâches de lecture
    q = summary[summary["campaign"] == "q_effect"].sort_values("median_tasks")
    q = q[q["method"] == "spark"]
    if not q.empty:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(q["block_windows"], q["median_s"], "o-")
        ax.set_xscale("log")
        ax.set_xlabel("secondes de signal décodées par tâche W (moins de tâches si W grand)")
        ax.set_ylabel("durée (s, médiane)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "fig_effet_Q.png", dpi=160)
        plt.close(fig)
        made.append("fig_effet_Q.png")
    return made


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(RESULTS_DIR / "benchmarks"))
    args = ap.parse_args()
    d = Path(args.dir)
    runs = pd.read_csv(d / "runs.csv")
    summary = summarize(runs)
    summary.to_csv(d / "summary.csv", index=False)
    sp = speedup_table(summary)
    sp.to_csv(d / "speedup.csv", index=False)
    failed = runs[(runs["status"] != "ok") | (runs["equivalence"] == "ECART")]
    failed.to_csv(d / "essais_echoues.csv", index=False)
    made = _plot(summary, sp, d)
    print(f"{len(runs)} exécutions, {len(failed)} échec(s) ; tableaux : summary.csv, speedup.csv ; figures : {made}")


if __name__ == "__main__":
    main()
