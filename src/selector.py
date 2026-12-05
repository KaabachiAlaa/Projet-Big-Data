"""J5 : règle de choix de configuration Spark (p cœurs, P partitions de shuffle) sous délai, testée sur des lots
non utilisés pour son réglage (question Q3).

Règle (fixée AVANT de regarder les lots de test) :
  1. Réglage : sur les lots de calibration (campagne q3_cal), pour chaque configuration (p, P), ajuster par moindres
     carrés une droite  T(V) = a + b V  (V en nombre de fichiers d'une heure).
  2. Choix : pour un volume V et un délai D, parmi les configurations dont T(V) (1 + marge) <= D, prendre celle de
     COÛT minimal, coût = p * T (secondes-cœur) ; à égalité, la plus rapide. Si aucune n'est admissible, prendre la plus rapide.
  3. Variantes comparées (guide, section 22) :
       B2 : configuration (p, P) FIXE choisie sur les lots de calibration (guide : « B2 = p et P fixes, choisis sur les lots de réglage »),
       B3 : choix des ressources seules (p), partitions fixées à P=16,
       B4 : choix conjoint (p, P), avec marge de sécurité,
       B4 sans marge (ablation) et B0 (Python mono-processus, 1 cœur) comme référence.
  4. Évaluation : sur les lots de test (campagne q3_test), durée MESURÉE de la configuration choisie (médiane des
     répétitions) : respect du délai et coût.

Usage :  python -m src.selector [--margin 0.15] [--deadlines 15 20 30 45 60]
Écrit results/benchmarks/selector_results.csv et selector_summary.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import RESULTS_DIR

DEADLINES = [15.0, 20.0, 30.0, 45.0, 60.0]
FIXED_P_B3 = 16
B2 = dict(p=4, P=64)


def fit_models(cal: pd.DataFrame) -> dict:
    """{(p, P): (a, b)} : T(V) = a + b V, ajustement par moindres carrés sur les médianes de calibration."""
    models = {}
    med = cal.groupby(["p", "P", "size_s"])["duration_s"].median().reset_index()
    for (p, P), g in med.groupby(["p", "P"]):
        if g["size_s"].nunique() < 2:
            continue
        b, a = np.polyfit(g["size_s"].to_numpy(float), g["duration_s"].to_numpy(float), 1)
        models[(int(p), int(P))] = (float(a), float(b))
    return models


def choose(models: dict, volume: float, deadline: float, margin: float, fixed_P: int | None = None):
    """Configuration (p, P) choisie par la règle ; `fixed_P` restreint le choix aux ressources seules (B3)."""
    cands = []
    for (p, P), (a, b) in models.items():
        if fixed_P is not None and P != fixed_P:
            continue
        t = a + b * volume
        cands.append((p, P, t, p * t))
    ok = [c for c in cands if c[2] * (1 + margin) <= deadline]
    if ok:
        return min(ok, key=lambda c: (c[3], c[2]))[:2]
    return min(cands, key=lambda c: c[2])[:2]


def b2_fixed(models: dict, cal_volumes, deadline: float, margin: float):
    """B2 : UNE configuration (p, P) fixe, choisie sur les lots de calibration : la moins coûteuse qui tient le délai
    sur tous les volumes de calibration ; sinon la plus rapide sur le plus gros lot de calibration."""
    vmax = max(cal_volumes)
    ok = []
    for (p, P), (a, b) in models.items():
        if all((a + b * v) * (1 + margin) <= deadline for v in cal_volumes):
            ok.append((p, P, p * float(np.mean([a + b * v for v in cal_volumes]))))
    if ok:
        return min(ok, key=lambda c: c[2])[:2]
    return min(models, key=lambda k: models[k][0] + models[k][1] * vmax)


def evaluate(runs: pd.DataFrame, deadlines=DEADLINES, margin: float = 0.15, test_campaign: str = "q3_test",
             cal_campaign: str = "q3_cal", spark_method: str = "spark", b0_campaign: str | None = None) -> pd.DataFrame:
    """`spark_method` = "spark" (AQE désactivé) ou "spark_aqe" (campagnes *_aqe) : la même politique AQE sert à la
    calibration et au test de B2, B3 et B4. B0 est lu dans `b0_campaign` (par défaut la campagne de test)."""
    ok = runs[runs["status"] == "ok"]
    cal = ok[(ok["campaign"] == cal_campaign) & (ok["method"] == spark_method)]
    test = ok[ok["campaign"] == test_campaign]
    models = fit_models(cal)
    med = test.groupby(["method", "size_s", "p", "P"])["duration_s"].median()
    b0_runs = ok[ok["campaign"] == (b0_campaign or test_campaign)]
    b0_med = b0_runs[b0_runs["method"] == "B0"].groupby("size_s")["duration_s"].median()
    cal_volumes = sorted(cal["size_s"].unique())
    rows = []
    for V in sorted(test["size_s"].unique()):
        measured = {(p, P): t for (m, s, p, P), t in med.items() if m == spark_method and s == V}
        for D in deadlines:
            # oracle : configuration mesurée de coût minimal parmi celles qui respectent D
            feas = {k: v for k, v in measured.items() if v <= D}
            oracle = min(feas.items(), key=lambda kv: kv[0][0] * kv[1])[1] * min(feas, key=lambda k: k[0] * feas[k])[0] \
                if feas else np.nan
            picks = {
                "B3 ressources seules": choose(models, V, D, margin, fixed_P=FIXED_P_B3),
                "B4 choix conjoint": choose(models, V, D, margin),
                "B4 sans marge": choose(models, V, D, 0.0),
            }
            for name, (p, P) in picks.items():
                t = measured.get((p, P), np.nan)
                rows.append(dict(method=name, volume_files=V, deadline_s=D, p=p, P=P, measured_s=t,
                                 cost_core_s=p * t, met=bool(t <= D), oracle_cost=oracle))
            p2, P2 = b2_fixed(models, cal_volumes, D, margin)
            b2 = measured.get((p2, P2), np.nan)
            rows.append(dict(method="B2 p,P fixes (réglés sur calibration)", volume_files=V, deadline_s=D, p=p2, P=P2,
                             measured_s=b2, cost_core_s=p2 * b2, met=bool(b2 <= D), oracle_cost=oracle))
            b0 = b0_med.get(V, np.nan)
            if np.isnan(b0):
                continue
            rows.append(dict(method="B0 Python (1 cœur)", volume_files=V, deadline_s=D, p=1, P=0, measured_s=b0,
                             cost_core_s=b0, met=bool(b0 <= D), oracle_cost=oracle))
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    g = res.groupby("method")
    out = g.agg(cases=("met", "size"), deadline_met_rate=("met", "mean"), mean_cost_core_s=("cost_core_s", "mean"),
                mean_time_s=("measured_s", "mean")).reset_index()
    met = res[res["met"]].groupby("method")["cost_core_s"].mean().rename("mean_cost_when_met_core_s")
    out = out.merge(met, on="method", how="left")
    ref = out.loc[out["method"].str.startswith("B2"), "mean_cost_core_s"]
    if len(ref):
        c_ref = float(ref.iloc[0])
        out["gain_G_vs_B2_pct"] = 100 * (c_ref - out["mean_cost_core_s"]) / c_ref   # G du guide ; R = deadline_met_rate
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(RESULTS_DIR / "benchmarks"))
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--deadlines", type=float, nargs="+", default=DEADLINES)
    ap.add_argument("--test-campaign", default="q3_test", help="q3_test (4, 8, 16 fichiers) ou q3_big (32 fichiers)")
    ap.add_argument("--tag", default="", help="suffixe des fichiers de sortie, ex. _big")
    ap.add_argument("--cal-campaign", default="q3_cal", help="q3_cal (AQE désactivé) ou q3_cal_aqe")
    ap.add_argument("--spark-method", default="spark", choices=["spark", "spark_aqe"])
    ap.add_argument("--b0-campaign", default=None, help="campagne où lire B0 (ex. q3_test pour q3_test_aqe)")
    args = ap.parse_args()
    d = Path(args.dir)
    runs = pd.read_csv(d / "runs.csv")
    res = evaluate(runs, args.deadlines, args.margin, args.test_campaign, args.cal_campaign, args.spark_method,
                   args.b0_campaign)
    res.to_csv(d / f"selector_results{args.tag}.csv", index=False)
    summ = summarize(res)
    summ.to_csv(d / f"selector_summary{args.tag}.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
