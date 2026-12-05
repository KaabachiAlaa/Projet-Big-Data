"""Distribution des durées de tâches Spark (guide, section 22 : « distribution des temps de tâches ou des tailles de
partitions pour expliquer un résultat »).

Lit les fichiers <préfixe>_spark_diagnostics.json de plusieurs exécutions et trace, pour l'étape la plus lourde de chacune,
les quantiles 0, 25, 50, 75 et 100 % de la durée des tâches. Le rapport max/médiane mesure l'asymétrie (tâche lente).

Usage : python -m src.task_distribution --run P16=results/diag/P16 --run P256=results/diag/P256 --out results/diag
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict | None:
    files = sorted(Path(path).glob("*_spark_diagnostics.json"))
    if not files:
        return None
    d = json.loads(files[0].read_text(encoding="utf-8"))
    tt = d.get("task_times")
    return None if not tt else dict(tasks_total=d.get("tasks_total"), **tt["heaviest_stage"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="étiquette=dossier de sortie d'une exécution")
    ap.add_argument("--out", default="results/diag")
    args = ap.parse_args()
    rows = []
    for item in args.run:
        label, path = item.split("=", 1)
        info = load(Path(path))
        if info is None:
            print(f"{label}: pas de durées de tâches dans {path}")
            continue
        q = info["quantiles_ms"]
        rows.append((label, info["tasks"], q))
        print(f"{label:>10}  tâches de l'étape lourde = {info['tasks']:>5}  min/25/50/75/max (ms) = "
              f"{' / '.join(f'{x:.0f}' for x in q)}  max/médiane = {info['skew_max_over_median']}")
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for i, (label, n, q) in enumerate(rows):
        ax.vlines(i, q[0], q[4], color="0.55", lw=2)
        ax.plot([i] * 5, q, "o", ms=4)
        ax.annotate(f"{n} tâches", (i, q[4]), textcoords="offset points", xytext=(6, 0), fontsize=8)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylabel("durée d'une tâche (ms) : min, quartiles, max")
    ax.set_title("Durées de tâches de l'étape la plus lourde")
    ax.grid(alpha=0.3)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "fig_task_distribution.png", dpi=150)
    print(f"figure : {out / 'fig_task_distribution.png'}")


if __name__ == "__main__":
    main()
