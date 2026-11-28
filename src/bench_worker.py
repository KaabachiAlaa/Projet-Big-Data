"""Processus de mesure de B0 (Python local par blocs) pour le banc J4.

Fait exactement le travail des références J2 (traitement A, lecture par blocs, même sortie CSV) et enregistre la
durée du traitement seul (calcul + écriture) dans bench_b0.json. Lancé par `python -m src.benchmark`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .metropt3_reference import ANALOG_VARS, compute_features as metro_features
from .ukdale_reference import compute_features as uk_features, read_calibration


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["ukdale", "metropt3"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--calibration")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if args.dataset == "ukdale":
        feats = uk_features(args.input, read_calibration(args.calibration), max_seconds=args.max_seconds)
        feats.to_csv(out / "ukdale_features.csv", index=False)
    else:
        feats = metro_features(args.input, ANALOG_VARS)
        feats.to_csv(out / "metropt3_features.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    dt = time.perf_counter() - t0
    (out / "bench_b0.json").write_text(
        json.dumps({"duration_s": round(dt, 3), "windows": len(feats), "threads": 1}), encoding="utf-8")
    print(f"B0 {args.dataset} : {len(feats)} fenêtres en {dt:.2f} s")


if __name__ == "__main__":
    main()
