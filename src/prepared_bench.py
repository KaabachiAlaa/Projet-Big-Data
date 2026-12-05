"""Périmètre « depuis les données préparées » (guide, protocole P2) : traitement B lu depuis le Parquet du traitement A.

Le Parquet est produit une seule fois par :
    python -m src.ukdale_spark --input <FLAC...> --calibration ... --master local[4] --keep-file --no-datamining \
        --parquet-out results/prepared/ukdale_A_<N>f
Son coût (décodage + écriture) est le coût de préparation, rapporté à part (ukdale_spark_run.json).

Ce script mesure ensuite, dans un processus séparé par exécution, le traitement B depuis ce Parquet :
    --engine python : pyarrow/pandas, une série par fichier (src.datamining_features.ukdale_datamining)
    --engine spark  : Spark local[p], fonctions de fenêtre partitionnées par fichier (src.datamining_spark)
Chaque exécution écrit sa sortie en Parquet dans un dossier unique, puis ajoute une ligne à prepared_runs.csv.
Avec --check, la sortie Spark est comparée à la sortie Python du même lot (tolérance du projet).

Exemples :
    python -m src.prepared_bench --parquet results/prepared/ukdale_A_32f --engine python --rep 1
    python -m src.prepared_bench --parquet results/prepared/ukdale_A_32f --engine spark --p 4 --P 16 --rep 1 --check
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from .common import RESULTS_DIR, compare_results
from .datamining_features import ukdale_datamining

OUT = RESULTS_DIR / "prepared"
KEYS = ["file", "window_index"]


def run_python(parquet: Path, out: Path) -> int:
    feats = pd.read_parquet(parquet)
    parts = []
    for f, g in feats.groupby("file", sort=True):
        dm = ukdale_datamining(g.drop(columns="file").reset_index(drop=True))
        dm.insert(0, "file", f)
        parts.append(dm)
    res = pd.concat(parts, ignore_index=True)
    res.to_parquet(out / "part-python.parquet", index=False)
    return len(res)


def run_spark(parquet: Path, out: Path, p: int, P: int, aqe: bool) -> int:
    from .datamining_spark import ukdale_datamining_spark
    from .spark_common import get_spark, spark_path

    spark = get_spark(f"local[{p}]", P, "4g", "prepared-B", aqe=aqe, ui=False)
    feats = spark.read.parquet(spark_path(parquet))
    dm = ukdale_datamining_spark(feats, 5.0, ("file",))
    dm.write.mode("errorifexists").parquet(spark_path(out / "spark"))
    n = spark.read.parquet(spark_path(out / "spark")).count()   # lecture de la sortie écrite, pas un substitut au calcul
    spark.stop()
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True, help="dossier Parquet du traitement A (avec la colonne file)")
    ap.add_argument("--engine", choices=["python", "spark"], required=True)
    ap.add_argument("--p", type=int, default=1)
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--aqe", action="store_true")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--check", action="store_true", help="comparer à la sortie Python du même lot (doit exister)")
    args = ap.parse_args()

    src = Path(args.parquet)
    lot = src.name
    run_id = f"prepared-{lot}-{args.engine}-p{args.p}-P{args.P}{'-aqe' if args.aqe else ''}-r{args.rep}"
    out = OUT / "runs" / run_id
    if out.exists():
        raise SystemExit(f"{out} existe déjà : chemin de sortie unique par exécution")
    out.mkdir(parents=True)

    t0 = time.perf_counter()
    rows = run_python(src, out) if args.engine == "python" else run_spark(src, out, args.p, args.P, args.aqe)
    duration = round(time.perf_counter() - t0, 3)

    equivalence = "reference" if args.engine == "python" else "non_verifie"
    if args.check and args.engine == "spark":
        ref_files = sorted((OUT / "runs").glob(f"prepared-{lot}-python-*/part-python.parquet"))
        if not ref_files:
            raise SystemExit("lancer d'abord --engine python sur ce lot (référence)")
        ref = pd.read_parquet(ref_files[0])
        res = pd.read_parquet(out / "spark")[ref.columns]
        try:
            compare_results(res, ref, KEYS)
            equivalence = "ok"
        except AssertionError as e:
            equivalence = f"ecart: {e}"

    prepared_bytes = sum(f.stat().st_size for f in src.rglob("*.parquet"))
    row = dict(run_id=run_id, lot=lot, engine=args.engine, p=args.p if args.engine == "spark" else 1,
               P=args.P if args.engine == "spark" else 0, aqe=args.aqe, rep=args.rep, duration_s=duration, rows=rows,
               prepared_bytes=prepared_bytes, equivalence=equivalence, started_at=datetime.now().isoformat(timespec="seconds"))
    log = OUT / "prepared_runs.csv"
    new = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
