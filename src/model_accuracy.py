"""Précision du modèle de durée de Q3 sur les lots réservés, et contrôle de la marge sur la calibration seule.

1. Modèle : les droites T(V) = a + b V de src.selector, ajustées sur q3_cal (1, 2, 4 fichiers), sans changement.
2. Lots réservés : pour chaque configuration (p, P) et chaque volume de q3_test (4, 8, 16) et q3_big (32),
   durée prédite contre durée mesurée (médiane des répétitions) ; erreur relative (prédite - mesurée) / mesurée.
3. Marge (calibration seule, aucun lot de test) : droite ajustée sur 1 et 2 fichiers, prédiction à 4 fichiers ;
   la sous-estimation observée donne la marge qui aurait suffi sur la calibration.

Usage : python -m src.model_accuracy --dir results/benchmarks_ami
Écrit model_accuracy.csv et margin_check.csv dans le même dossier.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .selector import fit_models


def accuracy(runs: pd.DataFrame) -> pd.DataFrame:
    ok = runs[runs["status"] == "ok"]
    cal = ok[(ok["campaign"] == "q3_cal") & (ok["method"] == "spark")]
    models = fit_models(cal)
    test = ok[ok["campaign"].isin(["q3_test", "q3_big"]) & (ok["method"] == "spark")]
    med = test.groupby(["campaign", "size_s", "p", "P"])["duration_s"].median().reset_index()
    rows = []
    for r in med.itertuples():
        a, b = models[(int(r.p), int(r.P))]
        pred = a + b * r.size_s
        rows.append(dict(campaign=r.campaign, volume_files=int(r.size_s), p=int(r.p), P=int(r.P), a=a, b=b,
                         predicted_s=pred, measured_s=r.duration_s, rel_error=(pred - r.duration_s) / r.duration_s))
    return pd.DataFrame(rows)


def margin_check(runs: pd.DataFrame) -> pd.DataFrame:
    ok = runs[runs["status"] == "ok"]
    cal = ok[(ok["campaign"] == "q3_cal") & (ok["method"] == "spark")]
    med = cal.groupby(["p", "P", "size_s"])["duration_s"].median().reset_index()
    rows = []
    for (p, P), g in med.groupby(["p", "P"]):
        g = g.set_index("size_s")["duration_s"]
        b, a = np.polyfit([1.0, 2.0], [g[1], g[2]], 1)
        pred = a + 4 * b
        rows.append(dict(p=int(p), P=int(P), predicted_4_s=pred, measured_4_s=g[4],
                         rel_error=(pred - g[4]) / g[4], margin_needed=max(0.0, g[4] / pred - 1)))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/benchmarks_ami")
    d = Path(ap.parse_args().dir)
    runs = pd.read_csv(d / "runs.csv")
    acc = accuracy(runs)
    acc.to_csv(d / "model_accuracy.csv", index=False)
    mc = margin_check(runs)
    mc.to_csv(d / "margin_check.csv", index=False)
    print(acc.to_string(index=False))
    print(acc.groupby("volume_files")["rel_error"].agg(["mean", "min", "max"]).to_string())
    print(mc.to_string(index=False))


if __name__ == "__main__":
    main()
