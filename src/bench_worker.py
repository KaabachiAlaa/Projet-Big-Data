"""Processus de mesure de B0 (Python local par blocs) pour le banc J4.

Fait exactement le travail des références J2 (traitement A, lecture par blocs, même sortie CSV) et enregistre la
durée du traitement seul (calcul + écriture) dans bench_b0.json. Lancé par `python -m src.benchmark`.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .metropt3_reference import ANALOG_VARS, compute_features as metro_features
from .ukdale_reference import compute_features as uk_features, read_calibration


def _one_file(args: tuple) -> pd.DataFrame:
    """Traitement A d'un fichier FLAC (exécuté dans un processus de travail) ; colonne `file` en tête."""
    path, cal = args
    feats = uk_features(path, cal)
    feats.insert(0, "file", Path(path).name)
    return feats


def run_files(paths: list[str], cal: dict, workers: int) -> pd.DataFrame:
    """B0 sur plusieurs fichiers : un fichier par tâche, `workers` processus (1 = mono-processus)."""
    jobs = [(p, cal) for p in paths]
    if workers <= 1:
        parts = [_one_file(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_one_file, jobs))
    return pd.concat(parts, ignore_index=True).sort_values(["file", "window_index"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["ukdale", "ukdale_files", "metropt3"], required=True)
    ap.add_argument("--input", required=True, nargs="+")
    ap.add_argument("--workers", type=int, default=1, help="processus (ukdale_files)")
    ap.add_argument("--calibration")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if args.dataset == "ukdale_files":
        feats = run_files(args.input, read_calibration(args.calibration), args.workers)
        feats.to_csv(out / "ukdale_features.csv", index=False)
    elif args.dataset == "ukdale":
        feats = uk_features(args.input[0], read_calibration(args.calibration), max_seconds=args.max_seconds)
        feats.to_csv(out / "ukdale_features.csv", index=False)
    else:
        feats = metro_features(args.input[0], ANALOG_VARS)
        feats.to_csv(out / "metropt3_features.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    dt = time.perf_counter() - t0
    (out / "bench_b0.json").write_text(
        json.dumps({"duration_s": round(dt, 3), "windows": len(feats), "workers": args.workers}), encoding="utf-8")
    print(f"B0 {args.dataset} : {len(feats)} fenêtres en {dt:.2f} s")


if __name__ == "__main__":
    main()
