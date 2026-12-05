"""Exemple de fouille de données sur MetroPT-3 (exigé par le sujet) : IsolationForest sur les indicateurs par fenêtres.

Protocole FIXÉ AVANT de regarder le test (guide, section 18) :
  - table : indicateurs du traitement B (moyenne, écart-type de population, écart à l'historique pondéré) des 7 signaux
    analogiques, sur les fenêtres de 5 minutes présentes (les fenêtres manquantes ne sont ni remplies ni scorées) ;
  - apprentissage : du début jusqu'au 2020-04-10 (avant le premier rapport de panne, marge de 8 jours). Cette période n'est
    PAS certifiée saine : l'absence de rapport n'est pas une preuve de bon fonctionnement ;
  - validation : du 2020-04-10 au 2020-04-17 (aucun rapport) ; le seuil de score est le quantile 99,5 % des scores de validation ;
  - règle d'alerte : score au-dessus du seuil sur 6 fenêtres consécutives (30 minutes) ; une alerte commence à la 1re fenêtre
    de la séquence, et se termine quand la séquence s'interrompt ;
  - test : à partir du 2020-04-18 ; intervalles de panne (fiche d'audit J1, à recontrôler dans le PDF original) : voir FAILURES ;
  - mesures : fausses alertes par jour observé (hors intervalles de panne élargis de 12 h de chaque côté, exclus du décompte),
    incidents détectés (alerte commençant dans l'intervalle) parmi les incidents évaluables (au moins la moitié des fenêtres
    présentes), délai de détection (début de l'alerte moins début du rapport).
  Détecter un incident en cours n'est pas prédire une panne avant son apparition.

Usage : python -m src.metropt3_anomaly_example [--input results/metropt3/metropt3_datamining.csv] [--out results/metropt3]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SIGNALS = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
FAILURES = [("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"),
            ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00")]
TRAIN_END, VAL_END, TEST_START = "2020-04-10", "2020-04-17", "2020-04-18"
QUANTILE, RUN_LENGTH, EXCLUDE_H, SEED = 0.995, 6, 12, 20260301


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [f"{s}_{k}" for s in SIGNALS for k in ("mean", "std_pop")] + [f"{s}_mean_vs_hist" for s in SIGNALS]
    return [c for c in cols if c in df.columns]


def alert_runs(flag: np.ndarray, length: int) -> list[tuple[int, int]]:
    """Séquences de `length` fenêtres consécutives (indices) où flag est vrai ; renvoie (début, fin) inclus."""
    runs, start = [], None
    for i, f in enumerate(list(flag) + [False]):
        if f and start is None:
            start = i
        if not f and start is not None:
            if i - start >= length:
                runs.append((start, i - 1))
            start = None
    return runs


def evaluate(df: pd.DataFrame, scores: pd.Series, threshold: float, failures=FAILURES) -> dict:
    t = pd.to_datetime(df["window_start"])
    flag = (scores.reindex(df.index).to_numpy() >= threshold)
    test = (t >= pd.Timestamp(TEST_START)).to_numpy()
    idx = np.where(test)[0]
    runs = [(idx[a], idx[b]) for a, b in alert_runs(flag[idx], RUN_LENGTH)]
    starts = [t.iloc[a] for a, _ in runs]
    iv = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in failures]
    excl = [(a - pd.Timedelta(EXCLUDE_H, unit="h"), b + pd.Timedelta(EXCLUDE_H, unit="h")) for a, b in iv]
    false_alerts = [s for s in starts if not any(a <= s <= b for a, b in excl)]
    observed = ((t >= pd.Timestamp(TEST_START)) & ~df["is_missing_window"].astype(bool)).sum() * 5 / 1440
    excluded_days = sum((min(b, t.iloc[-1]) - max(a, pd.Timestamp(TEST_START))).total_seconds() / 86400
                        for a, b in excl if b >= pd.Timestamp(TEST_START))
    days = max(observed - excluded_days, 1e-9)
    out = dict(windows_test=int(test.sum()), alerts=len(starts), false_alerts=len(false_alerts),
               observed_days=round(float(observed), 2), false_alerts_per_day=round(len(false_alerts) / days, 3),
               incidents=[])
    for a, b in iv:
        inside = (t >= a) & (t <= b) & ~df["is_missing_window"].astype(bool)
        total = ((t >= a) & (t <= b)).sum()
        evaluable = total > 0 and inside.sum() >= total / 2
        hit = [s for s in starts if a <= s <= b]
        out["incidents"].append(dict(start=str(a), end=str(b), windows_present=int(inside.sum()), windows_expected=int(total),
                                     evaluable=bool(evaluable), detected=bool(hit) if evaluable else None,
                                     delay_min=(round((hit[0] - a).total_seconds() / 60, 1) if hit and evaluable else None)))
    # Diagnostic DESCRIPTIF (a posteriori, ne modifie ni le seuil ni la règle) : où se situent les scores ?
    sc = scores.reindex(df.index)
    tt = t.reset_index(drop=True)
    sc_arr = sc.to_numpy()
    in_any = np.zeros(len(df), dtype=bool)
    for k, (a, b) in enumerate(iv):
        m = ((tt >= a) & (tt <= b)).to_numpy() & ~np.isnan(sc_arr)
        in_any |= m
        out["incidents"][k].update(score_median=(round(float(np.median(sc_arr[m])), 4) if m.any() else None),
                                   score_max=(round(float(sc_arr[m].max()), 4) if m.any() else None),
                                   share_above_threshold=(round(float((sc_arr[m] >= threshold).mean()), 4) if m.any() else None))
    out_mask = test & ~in_any & ~np.isnan(sc_arr)
    out["outside_incidents"] = dict(windows=int(out_mask.sum()),
                                    score_median=round(float(np.median(sc_arr[out_mask])), 4),
                                    score_max=round(float(sc_arr[out_mask].max()), 4),
                                    share_above_threshold=round(float((sc_arr[out_mask] >= threshold).mean()), 4))
    ev = [i for i in out["incidents"] if i["evaluable"]]
    out["incidents_evaluable"] = len(ev)
    out["incidents_detected"] = sum(1 for i in ev if i["detected"])
    return out


def run(df: pd.DataFrame) -> dict:
    from sklearn.ensemble import IsolationForest

    df = df.reset_index(drop=True)
    cols = feature_columns(df)
    ok = ~df["is_missing_window"].astype(bool) & df[cols].notna().all(axis=1)
    t = pd.to_datetime(df["window_start"])
    train = ok & (t < pd.Timestamp(TRAIN_END))
    val = ok & (t >= pd.Timestamp(TRAIN_END)) & (t < pd.Timestamp(VAL_END) + pd.Timedelta(1, unit="D"))
    mu, sd = df.loc[train, cols].mean(), df.loc[train, cols].std(ddof=0).replace(0, 1)
    z = (df[cols] - mu) / sd
    model = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=1).fit(z[train])
    scores = pd.Series(-model.score_samples(z[ok]), index=df.index[ok])        # grand = plus anormal
    threshold = float(np.quantile(scores[val[ok]], QUANTILE))
    res = evaluate(df[ok | df["is_missing_window"].astype(bool)], scores, threshold)
    # Décompte sur la grille complète (positions notées, vides, et observées mais écartées faute d'indicateur complet) :
    # windows_test et windows_expected ci-dessus excluent les fenêtres écartées.
    te = t >= pd.Timestamp(TEST_START)
    miss = df["is_missing_window"].astype(bool)
    res["grid_test"] = dict(positions=int(te.sum()), scored=int((te & ok).sum()), missing=int((te & miss).sum()),
                            observed_not_scored=int((te & ~ok & ~miss).sum()))
    for inc, (a, b) in zip(res["incidents"], FAILURES):
        inc["grid_positions"] = int(((t >= pd.Timestamp(a)) & (t <= pd.Timestamp(b))).sum())
    res.update(features=cols, train_windows=int(train.sum()), validation_windows=int(val.sum()), threshold=round(threshold, 4),
               quantile=QUANTILE, run_length=RUN_LENGTH, seed=SEED)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="results/metropt3/metropt3_datamining.csv")
    ap.add_argument("--out", default="results/metropt3")
    args = ap.parse_args()
    res = run(pd.read_csv(args.input))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metropt3_anomaly_example.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "features"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
