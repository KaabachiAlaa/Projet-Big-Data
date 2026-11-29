"""Rapport d'équivalence Python / PySpark sur les fichiers de résultats (livrable J3).

Compare, par clé de fenêtre, les CSV de la référence Python (results/<dataset>/) à ceux de la
version Spark (results/spark/<dataset>/) : mêmes fenêtres, mêmes effectifs, valeurs proches
selon la tolérance figée en J1 (|v - r| <= 1e-9 + 1e-9 |r|, r = référence Python).
Écrit results/spark/equivalence_report.json : lignes comparées, écart maximal par colonne, verdict.

Usage :
    python -m src.compare_python_spark
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import ABS_TOL, REL_TOL, RESULTS_DIR, within_tolerance

CASES = [
    ("metropt3", "A", "metropt3_features.csv", "window_start"),
    ("metropt3", "B", "metropt3_datamining.csv", "window_start"),
    ("ukdale", "A", "ukdale_features.csv", "window_index"),
    ("ukdale", "B", "ukdale_datamining.csv", "window_index"),
]


def compare_files(ref_path, res_path, key) -> dict:
    """`key` : nom de colonne, ou liste de colonnes (ex. fichier + fenêtre pour plusieurs FLAC)."""
    keys = [key] if isinstance(key, str) else list(key)
    ref = pd.read_csv(ref_path, float_precision="round_trip").sort_values(keys).reset_index(drop=True)
    res = pd.read_csv(res_path, float_precision="round_trip").sort_values(keys).reset_index(drop=True)
    out = {"rows_python": len(ref), "rows_spark": len(res),
           "same_columns": list(ref.columns) == list(res.columns),
           "same_keys": bool(len(ref) == len(res) and all((ref[k].to_numpy() == res[k].to_numpy()).all() for k in keys))}
    worst, worst_abs, worst_use, bad_cols, per_col = 0.0, 0.0, 0.0, [], {}
    if out["same_columns"] and out["same_keys"]:
        for c in ref.columns:
            if c in keys:
                continue
            if pd.api.types.is_numeric_dtype(ref[c]) or ref[c].dtype == bool:
                r, v = ref[c].to_numpy(float), res[c].to_numpy(float)
                ok = within_tolerance(v, r)
                both = ~(np.isnan(r) | np.isnan(v))
                abs_err = float(np.max(np.abs(v[both] - r[both]), initial=0.0))
                rel_err = float(np.max(np.abs(v[both] - r[both]) / np.maximum(np.abs(r[both]), 1e-300), initial=0.0))
                if not ok.all():
                    bad_cols.append(c)
                if abs_err > 0:
                    per_col[c] = {"max_abs_error": abs_err, "max_rel_error": rel_err}
                use = float(np.max(np.abs(v[both] - r[both]) / (ABS_TOL + REL_TOL * np.abs(r[both])), initial=0.0))
                worst, worst_abs, worst_use = max(worst, rel_err), max(worst_abs, abs_err), max(worst_use, use)
            elif not (ref[c].fillna("") == res[c].fillna("")).all():
                bad_cols.append(c)
    out.update(columns_out_of_tolerance=bad_cols, max_abs_error_overall=worst_abs, max_rel_error_overall=worst,
               max_tolerance_used=worst_use,
               columns_with_nonzero_error=len(per_col), details=per_col,
               equivalent=bool(out["same_columns"] and out["same_keys"] and not bad_cols))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python-dir", default=str(RESULTS_DIR))
    ap.add_argument("--spark-dir", default=str(RESULTS_DIR / "spark"))
    ap.add_argument("--output", default=str(RESULTS_DIR / "spark" / "equivalence_report.json"))
    args = ap.parse_args()
    from pathlib import Path

    report = {"tolerance": {"abs_tol": ABS_TOL, "rel_tol": REL_TOL,
                            "rule": "|v - r| <= abs_tol + rel_tol * |r|, r = référence Python"}, "cases": {}}
    allok = True
    for ds, treat, name, key in CASES:
        a, b = Path(args.python_dir) / ds / name, Path(args.spark_dir) / ds / name
        if not (a.exists() and b.exists()):
            print(f"[ignoré] {ds} {treat} : fichier absent ({a if not a.exists() else b})")
            continue
        r = compare_files(a, b, key)
        report["cases"][f"{ds}_{treat}"] = r
        allok &= r["equivalent"]
        print(f"{ds:9s} {treat}: {r['rows_python']:>6} lignes  équivalent={r['equivalent']}  "
              f"écart abs. max={r['max_abs_error_overall']:.1e}  tolérance utilisée max={r['max_tolerance_used']:.1e} (doit être <= 1)")
    report["all_equivalent"] = bool(allok and report["cases"])
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("->", args.output)
    raise SystemExit(0 if report["all_equivalent"] else 1)


if __name__ == "__main__":
    main()
