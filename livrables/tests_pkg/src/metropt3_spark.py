"""MetroPT-3 en PySpark : Traitement A (fenêtres fixes de 5 minutes) puis B.

Reproduit `src/metropt3_reference.py` avec Spark DataFrame / SQL :
- fenêtres de 5 min alignées sur l'horloge : window_start = plancher du timestamp (borne basse
  incluse : 10:05:00 appartient à la fenêtre 10:05) ;
- n = nombre de LIGNES de la fenêtre (tous signaux confondus) ; par variable : moyenne (observations
  non pondérées par le temps), maximum, écart-type de population (stddev_pop, diviseur n) ;
- valeur non numérique ou vide : NULL pour cette variable seulement, la ligne reste comptée dans n ;
- ligne au timestamp illisible : exclue et comptée (`rows_bad_timestamp`) ;
- une fenêtre sans observation n'apparaît pas (traitement A) ;
- aucune lecture complète en mémoire : Spark lit le CSV par partitions de fichier, et
  `stddev_pop` fusionne les partitions avec une formule parallèle stable (comme Chan en J2).

Usage :
    python -m src.metropt3_spark --input "data/metropt3/MetroPT3(AirCompressor).csv"
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from .common import RESULTS_DIR
from .datamining_spark import metropt3_datamining_spark
from .metropt3_reference import ANALOG_VARS, BINARY_VARS, TS_COL, TS_FORMATS, detect_ts_format
from .spark_common import (
    TS_OUT_FORMAT, get_spark, run_diagnostics, spark_conf_snapshot, spark_path, to_pandas, write_diagnostics)

WINDOW_SECONDS = 300  # 5 minutes

# Formats Python de la référence -> motifs Spark (M, d, H acceptent 1 ou 2 chiffres comme strptime)
SPARK_TS_PATTERNS = {
    "%Y-%m-%d %H:%M:%S": "yyyy-MM-dd HH:mm:ss",
    "%m/%d/%Y %H:%M:%S": "M/d/yyyy H:m:s",
    "%m/%d/%Y %H:%M": "M/d/yyyy H:m",
}
ALL_VARS = ANALOG_VARS + BINARY_VARS


def read_metropt3(spark, csv_path: str | Path, variables: list[str] | None = None) -> tuple[DataFrame, str | None]:
    """Lit le CSV (tout en texte), détecte le format d'horodatage comme la référence (1000 premières
    lignes) et renvoie un DataFrame typé : `ts` (timestamp, NULL si illisible), `_id` (ordre de lecture)
    et les 15 colonnes en double (NULL si illisible ou vide ; NaN ramené à NULL)."""
    import pandas as pd

    variables = variables or ANALOG_VARS
    usecols = [TS_COL] + list(dict.fromkeys(variables + BINARY_VARS))
    raw = (
        spark.read.option("header", True)
        .option("inferSchema", False)
        .csv(spark_path(csv_path))
        .select(*usecols)
    )
    head = pd.Series([r[TS_COL] for r in raw.limit(1000).collect()], dtype="object")
    fmt = detect_ts_format(head) if len(head) else None

    t = F.col(TS_COL)
    if fmt is not None:
        ts = F.to_timestamp(t, SPARK_TS_PATTERNS[fmt])
    else:  # format mixte : on essaie les formats connus dans l'ordre
        ts = F.coalesce(*[F.to_timestamp(t, SPARK_TS_PATTERNS[f]) for f in TS_FORMATS])

    cols = [F.monotonically_increasing_id().alias("_id"), ts.alias("ts")]
    for c in usecols[1:]:
        x = F.col(c).cast("double")  # ANSI désactivé : texte illisible -> NULL
        cols.append(F.when(F.isnan(x), F.lit(None).cast("double")).otherwise(x).alias(c))
    return raw.select(*cols), fmt


def aggregate_windows(df: DataFrame, variables: list[str], window_seconds: int = WINDOW_SECONDS) -> DataFrame:
    """Traitement A sur un DataFrame typé : une ligne par fenêtre non vide."""
    ok = df.filter(F.col("ts").isNotNull())  # lignes sans timestamp lisible : écartées (et comptées à part)
    win = F.floor(F.unix_timestamp("ts") / window_seconds) * window_seconds
    aggs = [F.count(F.lit(1)).alias("n")]
    for v in variables:
        x = F.col(v)
        aggs += [
            F.avg(x).alias(f"{v}_mean"),
            F.max(x).alias(f"{v}_max"),
            F.stddev_pop(x).alias(f"{v}_std_pop"),
        ]
    return (
        ok.groupBy(F.timestamp_seconds(win).alias("window_start"))
        .agg(*aggs)
        .orderBy("window_start")
    )


def quality_report(df: DataFrame, fmt: str | None, windows: int, with_order_checks: bool = True) -> dict:
    """Mêmes compteurs que le rapport de qualité de la référence (hors `excluded_values`, journal
    ligne par ligne : seuls les totaux sont reproduits)."""
    usecols = [c for c in df.columns if c not in ("_id", "ts")]
    aggs = [
        F.count(F.lit(1)).alias("rows_read"),
        F.sum(F.col("ts").isNull().cast("long")).alias("rows_bad_timestamp"),
        # formatés côté Spark : collect() renverrait des datetime décalés si le poste n'est pas en UTC
        F.date_format(F.min("ts"), TS_OUT_FORMAT).alias("first_ts"),
        F.date_format(F.max("ts"), TS_OUT_FORMAT).alias("last_ts"),
    ]
    for c in usecols:
        aggs.append(F.sum(F.col(c).isNull().cast("long")).alias(f"inv_{c}"))
    for c in BINARY_VARS:
        aggs.append(
            F.sum((F.col(c).isNotNull() & ~F.col(c).isin(0.0, 1.0)).cast("long")).alias(f"oor_{c}")
        )
    r = df.agg(*aggs).collect()[0].asDict()
    q = {
        "rows_read": int(r["rows_read"]),
        "rows_bad_timestamp": int(r["rows_bad_timestamp"] or 0),
        "invalid_or_missing": {c: int(r[f"inv_{c}"] or 0) for c in usecols},
        "binary_out_of_domain": {c: int(r[f"oor_{c}"] or 0) for c in BINARY_VARS},
        "timestamp_format": fmt or "mixed",
        "first_timestamp": r["first_ts"],
        "last_timestamp": r["last_ts"],
        "windows": int(windows),
    }
    q["excluded_total"] = q["rows_bad_timestamp"] + sum(q["invalid_or_missing"].values())
    if with_order_checks:
        # pas entre lignes consécutives (ordre du fichier) parmi les lignes à timestamp lisible ;
        # fenêtre sans partitionBy : acceptable ici (un seul fichier, ~1,5 M lignes)
        w = Window.orderBy("_id")
        steps = (
            df.filter(F.col("ts").isNotNull())
            .select((F.unix_timestamp("ts") - F.lag(F.unix_timestamp("ts"), 1).over(w)).alias("step"))
            .agg(
                F.sum((F.col("step") < 0).cast("long")).alias("neg"),
                F.sum((F.col("step") == 0).cast("long")).alias("dup"),
            )
            .collect()[0]
        )
        q["non_monotonic_steps"] = int(steps["neg"] or 0)
        q["adjacent_duplicate_timestamps"] = int(steps["dup"] or 0)
    return q


def compute_features_spark(
    spark,
    csv_path: str | Path,
    variables: list[str] | None = None,
    window_seconds: int = WINDOW_SECONDS,
    report: dict | None = None,
    with_order_checks: bool = True,
) -> DataFrame:
    """Traitement A complet. Retourne un DataFrame Spark (window_start, n, <v>_mean/_max/_std_pop).
    Si `report` est un dict, il est rempli avec les contrôles de qualité (déclenche une action Spark)."""
    variables = variables or ANALOG_VARS
    df, fmt = read_metropt3(spark, csv_path, variables)
    feats = aggregate_windows(df, variables, window_seconds)
    if report is not None:
        feats = feats.cache()
        report.update(quality_report(df, fmt, feats.count(), with_order_checks))
    return feats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="CSV MetroPT-3 (lu en lecture seule)")
    ap.add_argument("--outdir", default=str(RESULTS_DIR / "spark" / "metropt3"))
    ap.add_argument("--master", default="local[*]", help='ex. "local[1]", "local[2]", "local[4]"')
    ap.add_argument("--shuffle-partitions", type=int, default=16)
    ap.add_argument("--driver-memory", default="4g")
    ap.add_argument("--all-variables", action="store_true", help="inclure aussi les 8 signaux d'état 0/1")
    ap.add_argument("--history-minutes", type=float, default=5.0)
    ap.add_argument("--no-datamining", action="store_true", help="ne pas calculer le traitement B")
    args = ap.parse_args()

    spark = get_spark(args.master, args.shuffle_partitions, args.driver_memory, "metropt3-j3")
    variables = ALL_VARS if args.all_variables else ANALOG_VARS
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    timings: dict = {}

    t0 = time.perf_counter()
    report: dict = {}
    feats = compute_features_spark(spark, args.input, variables, report=report)
    pdf = to_pandas(feats)  # action Spark : lecture + agrégation (déjà mise en cache par le rapport)
    timings["traitement_A_s"] = round(time.perf_counter() - t0, 3)
    pdf.to_csv(out / "metropt3_features.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    (out / "metropt3_quality_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(f"A : {len(pdf)} fenêtres -> {out / 'metropt3_features.csv'}  ({timings['traitement_A_s']} s)")

    plans = {"traitement_A": feats}
    if not args.no_datamining:
        t1 = time.perf_counter()
        dm_df = metropt3_datamining_spark(feats, args.history_minutes)
        plans["traitement_B"] = dm_df
        dm = to_pandas(dm_df)
        timings["traitement_B_s"] = round(time.perf_counter() - t1, 3)
        dm.to_csv(out / "metropt3_datamining.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
        print(f"B : {len(dm)} fenêtres ({int(dm['is_missing_window'].sum())} manquantes) -> "
              f"{out / 'metropt3_datamining.csv'}  ({timings['traitement_B_s']} s)")

    diag = run_diagnostics(spark, plans)
    write_diagnostics(diag, out, "metropt3")
    print(f"Journal : {diag['jobs']} jobs, {diag['stages']} étapes, {diag['tasks_total']} tâches "
          f"-> {out / 'metropt3_spark_diagnostics.json'}")
    (out / "metropt3_spark_run.json").write_text(
        json.dumps({"spark": spark_conf_snapshot(spark), "timings_local": timings,
                    "note": "durées indicatives (machine locale) ; les benchmarks sont l'objet de J4"},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    spark.stop()


if __name__ == "__main__":
    main()
