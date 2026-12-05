"""UK-DALE en PySpark : Traitement A (fenêtres d'1 seconde = 16 000 échantillons) puis B.

Reproduit `src/ukdale_reference.py`. Spark ne lit pas le FLAC : le DÉCODAGE est confié à des
tâches Spark (`mapInPandas`), chacune lisant son propre bloc du fichier par `seek` (le FLAC est
cherchable) avec `soundfile`. Aucun fichier n'est chargé en entier, aucun fichier intermédiaire
n'est écrit, et le décodage est distribué comme l'agrégation.

    liste de tâches (fichier, début, nb. d'échantillons)   <- blocs alignés sur les fenêtres
        └─ mapInPandas : décodage FLAC int32 brut (canal 0 = tension, canal 1 = courant)
            └─ Spark SQL : calibration, numéro de fenêtre = sample_idx DIV 16000,
               groupBy(fichier, fenêtre) -> n, Σi², Σu², Σu·i
                └─ i_rms = √(Σi²/n), u_rms = √(Σu²/n), p_mean = Σu·i/n

Règles (audit J1/J2) : calibration appliquée AVANT tout calcul ; fenêtre k = échantillons
[16000·k, 16000·(k+1)) numérotés depuis le début de CHAQUE fichier ; dernière fenêtre incomplète
conservée avec son effectif réel (n_samples) ; `phase_difference` NON appliquée ; fenêtres à cheval
sur deux fichiers non gérées (comme en J2).

Deux modes d'agrégation (même résultat, utiles à J4 pour isoler le goulot) :
- preaggregate=False (défaut) : les tâches renvoient les échantillons bruts, Spark SQL fait tout
  le calcul (calibration, carrés, sommes) ;
- preaggregate=True : chaque tâche renvoie déjà des sommes partielles par fenêtre (combiner) ;
  Spark ne fait que la somme finale. Beaucoup moins de données transférées JVM <-> Python.

Usage :
    python -m src.ukdale_spark --input data/ukdale/vi-1363392000_236972.flac \\
        --calibration data/ukdale/calibration_house_1.cfg
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from .common import RESULTS_DIR, UKDALE_SAMPLE_RATE, UKDALE_WINDOW_SIZE
from .datamining_spark import ukdale_datamining_spark
from .spark_common import get_spark, spark_path, run_diagnostics, spark_conf_snapshot, to_pandas, write_diagnostics
from .ukdale_reference import (
    CURRENT_CHANNEL,
    PLAUSIBLE_U_RMS,
    VOLTAGE_CHANNEL,
    read_calibration,
    start_unix_from_name,
)


def build_blocks(
    paths: Sequence[str | Path],
    window_size: int = UKDALE_WINDOW_SIZE,
    block_windows: int = 60,
    max_seconds: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Liste de tâches de décodage + table des fichiers.

    Chaque bloc commence sur une borne de fenêtre (début multiple de window_size) : aucune fenêtre
    n'est coupée entre deux tâches, sauf la fin du fichier (fenêtre incomplète). Vérifie fréquence
    et nombre de canaux comme la référence (ValueError sinon)."""
    import soundfile as sf

    block_frames = int(block_windows) * int(window_size)
    tasks, files = [], []
    for fid, p in enumerate(paths):
        p = str(Path(p).resolve())
        with sf.SoundFile(p) as f:
            if f.samplerate != UKDALE_SAMPLE_RATE:
                raise ValueError(f"Fréquence {f.samplerate} Hz au lieu de {UKDALE_SAMPLE_RATE} Hz")
            if f.channels != 2:
                raise ValueError(f"{f.channels} canal(aux) au lieu de 2")
            frames = f.frames
        if max_seconds is not None:
            frames = min(frames, int(max_seconds * UKDALE_SAMPLE_RATE))
        files.append({"file_id": fid, "file": Path(p).name, "start_unix": start_unix_from_name(p)})
        for start in range(0, frames, block_frames):
            tasks.append({"file_id": fid, "path": p, "start": start,
                          "frames": min(block_frames, frames - start)})
    if not tasks:
        raise ValueError("Aucun échantillon à lire.")
    return pd.DataFrame(tasks), pd.DataFrame(files)


SAMPLE_SCHEMA = "file_id int, sample_idx long, u_raw int, i_raw int"
SUMS_SCHEMA = "file_id int, window_index long, n_samples long, sum_i2 double, sum_u2 double, sum_ui double"


def _make_decoder(window_size: int, chunk_frames: int, preaggregate: bool, v_step: float, a_step: float):
    """Fonction `mapInPandas` : reçoit des lignes de tâches, produit des échantillons (ou des sommes)."""

    def decode(batches):
        import numpy as np
        import pandas as pd
        import soundfile as sf

        for tasks in batches:
            for t in tasks.itertuples(index=False):
                pos, remaining = int(t.start), int(t.frames)
                with sf.SoundFile(t.path) as f:
                    f.seek(pos)
                    while remaining > 0:
                        blk = f.read(min(chunk_frames, remaining), dtype="int32", always_2d=True)
                        m = len(blk)
                        if m == 0:
                            break
                        idx = pos + np.arange(m, dtype=np.int64)
                        if not preaggregate:
                            yield pd.DataFrame({
                                "file_id": np.full(m, t.file_id, dtype=np.int32),
                                "sample_idx": idx,
                                "u_raw": blk[:, 0],
                                "i_raw": blk[:, 1],
                            })
                        else:
                            u = blk[:, 0].astype(np.float64) * v_step  # calibration AVANT tout calcul
                            i = blk[:, 1].astype(np.float64) * a_step
                            w = idx // window_size
                            k = w - w[0]
                            nb = int(k[-1]) + 1
                            yield pd.DataFrame({
                                "file_id": np.full(nb, t.file_id, dtype=np.int32),
                                "window_index": w[0] + np.arange(nb, dtype=np.int64),
                                "n_samples": np.bincount(k, minlength=nb).astype(np.int64),
                                "sum_i2": np.bincount(k, weights=i * i, minlength=nb),
                                "sum_u2": np.bincount(k, weights=u * u, minlength=nb),
                                "sum_ui": np.bincount(k, weights=u * i, minlength=nb),
                            })
                        pos += m
                        remaining -= m

    return decode


def compute_features_spark(
    spark,
    flac_paths: str | Path | Sequence[str | Path],
    cal: dict,
    window_size: int = UKDALE_WINDOW_SIZE,
    block_windows: int = 60,
    max_seconds: float | None = None,
    preaggregate: bool = False,
    num_tasks: int | None = None,
) -> DataFrame:
    """Traitement A sur un ou plusieurs FLAC. Colonnes : file, window_index, window_start_s,
    [window_start_utc], n_samples, is_complete, i_rms, u_rms, p_mean (trié par fichier, fenêtre)."""
    if isinstance(flac_paths, (str, Path)):
        flac_paths = [flac_paths]
    # chunk de lecture : au plus 10 fenêtres à la fois (bornes la mémoire des tâches Python)
    chunk_frames = max(1, min(10 * window_size, block_windows * window_size))
    task_pdf, files_pdf = build_blocks(flac_paths, window_size, block_windows, max_seconds)

    n_tasks = num_tasks or min(len(task_pdf), max(1, spark.sparkContext.defaultParallelism * 2))
    tasks = spark.createDataFrame(task_pdf).repartition(n_tasks)
    decode = _make_decoder(
        window_size, chunk_frames, preaggregate,
        float(cal["volts_per_adc_step"]), float(cal["amps_per_adc_step"]),
    )

    if preaggregate:
        parts = tasks.mapInPandas(decode, SUMS_SCHEMA)
        sums = parts.groupBy("file_id", "window_index").agg(
            F.sum("n_samples").alias("n_samples"),
            F.sum("sum_i2").alias("sum_i2"),
            F.sum("sum_u2").alias("sum_u2"),
            F.sum("sum_ui").alias("sum_ui"),
        )
    else:
        samples = tasks.mapInPandas(decode, SAMPLE_SCHEMA)
        u = F.col("u_raw").cast("double") * float(cal["volts_per_adc_step"])  # calibration avant calcul
        i = F.col("i_raw").cast("double") * float(cal["amps_per_adc_step"])
        sums = (
            samples.withColumn("window_index", F.expr(f"sample_idx DIV {int(window_size)}"))
            .groupBy("file_id", "window_index")
            .agg(
                F.count(F.lit(1)).alias("n_samples"),
                F.sum(i * i).alias("sum_i2"),
                F.sum(u * u).alias("sum_u2"),
                F.sum(u * i).alias("sum_ui"),
            )
        )
    return finalize_spark(sums, spark.createDataFrame(files_pdf), window_size)


def finalize_spark(sums: DataFrame, files: DataFrame, window_size: int = UKDALE_WINDOW_SIZE) -> DataFrame:
    """Indicateurs par fenêtre à partir des sommes agrégées (mêmes formules que `finalize`)."""
    n = F.col("n_samples").cast("double")
    win_s = float(window_size) / UKDALE_SAMPLE_RATE
    out = (
        sums.join(F.broadcast(files), "file_id")
        .withColumn("window_start_s", F.col("window_index") * F.lit(win_s))
        .withColumn("is_complete", F.col("n_samples") == F.lit(int(window_size)))
        .withColumn("i_rms", F.sqrt(F.col("sum_i2") / n))
        .withColumn("u_rms", F.sqrt(F.col("sum_u2") / n))
        .withColumn("p_mean", F.col("sum_ui") / n)
    )
    cols = ["file", "window_index", "window_start_s"]
    if files.filter(F.col("start_unix").isNull()).limit(1).count() == 0:
        out = out.withColumn(
            "window_start_utc",
            F.date_format(
                F.timestamp_seconds(F.col("start_unix") + F.col("window_start_s")), "yyyy-MM-dd HH:mm:ss"
            ),
        )
        cols.append("window_start_utc")
    cols += ["n_samples", "is_complete", "i_rms", "u_rms", "p_mean"]
    return out.select(*cols).orderBy("file", "window_index")


def quality_report(feats: DataFrame, cal: dict, window_size: int, blocksize: int, max_seconds) -> dict:
    """Mêmes champs que le rapport de la référence (un seul fichier : champs globaux sur l'ensemble)."""
    n = F.col("n_samples").cast("double")
    r = feats.agg(
        F.sum("n_samples").alias("total"),
        F.count(F.lit(1)).alias("windows"),
        F.sum((~F.col("is_complete")).cast("long")).alias("incomplete"),
        F.sum(F.col("u_rms") ** 2 * n).alias("su2"),
        F.sum(F.col("i_rms") ** 2 * n).alias("si2"),
        F.max_by("n_samples", F.col("window_index")).alias("last_n"),
        F.collect_set("file").alias("files"),
    ).collect()[0]
    total = int(r["total"])
    u_glob = float(np.sqrt(r["su2"] / total))
    i_glob = float(np.sqrt(r["si2"] / total))
    return {
        "files": sorted(r["files"]),
        "sample_rate": UKDALE_SAMPLE_RATE,
        "window_size": window_size,
        "blocksize": blocksize,
        "max_seconds": max_seconds,
        "total_samples": total,
        "windows": int(r["windows"]),
        "incomplete_windows": int(r["incomplete"]),
        "last_window_samples": int(r["last_n"]),
        "channel_mapping": {"voltage": VOLTAGE_CHANNEL, "current": CURRENT_CHANNEL},
        "global_u_rms_v": u_glob,
        "global_i_rms_a": i_glob,
        "mapping_plausible": bool(PLAUSIBLE_U_RMS[0] <= u_glob <= PLAUSIBLE_U_RMS[1]),
        "calibration": cal,
        "phase_difference_applied": False,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, nargs="+", help="un ou plusieurs fichiers FLAC (lus en lecture seule)")
    ap.add_argument("--calibration", required=True, help="calibration_house_X.cfg")
    ap.add_argument("--outdir", default=str(RESULTS_DIR / "spark" / "ukdale"))
    ap.add_argument("--master", default="local[*]")
    ap.add_argument("--shuffle-partitions", type=int, default=16)
    ap.add_argument("--driver-memory", default="4g")
    ap.add_argument("--block-windows", type=int, default=60, help="fenêtres (secondes) décodées par tâche")
    ap.add_argument("--preaggregate", action="store_true", help="sommes partielles calculées dans les tâches")
    ap.add_argument("--max-seconds", type=float, default=None, help="extrait : N premières secondes de chaque fichier")
    ap.add_argument("--history-minutes", type=float, default=5.0)
    ap.add_argument("--no-datamining", action="store_true")
    ap.add_argument("--aqe", action="store_true", help="activer l'exécution adaptative (AQE) ; désactivée par défaut")
    ap.add_argument("--keep-file", action="store_true", help="garder la colonne `file` même pour un seul fichier")
    ap.add_argument("--parquet-out", default=None,
                    help="écrire aussi la table du traitement A en Parquet dans ce dossier (doit ne pas exister : "
                         "chemin unique par exécution) ; durée et octets consignés dans ukdale_spark_run.json")
    args = ap.parse_args()

    spark = get_spark(args.master, args.shuffle_partitions, args.driver_memory, "ukdale-j3", aqe=args.aqe)
    cal = read_calibration(args.calibration)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    multi = len(args.input) > 1 or args.keep_file
    timings: dict = {}

    t0 = time.perf_counter()
    feats = compute_features_spark(
        spark, args.input, cal, block_windows=args.block_windows,
        max_seconds=args.max_seconds, preaggregate=args.preaggregate,
    ).cache()
    pdf = to_pandas(feats, time_cols=())
    timings["traitement_A_s"] = round(time.perf_counter() - t0, 3)
    pdf.drop(columns=[] if multi else ["file"]).to_csv(out / "ukdale_features.csv", index=False)
    report = quality_report(feats, cal, UKDALE_WINDOW_SIZE, args.block_windows * UKDALE_WINDOW_SIZE, args.max_seconds)
    (out / "ukdale_quality_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"A : {len(pdf)} fenêtres -> {out / 'ukdale_features.csv'}  ({timings['traitement_A_s']} s)")
    parquet_info = None
    if args.parquet_out:
        # Données préparées (guide : « sauvegarder en Parquet compact ») : écriture par Spark, sans collect().
        # feats est en cache : on mesure ici l'écriture seule, pas un second décodage.
        tp = time.perf_counter()
        feats.write.mode("errorifexists").parquet(spark_path(args.parquet_out))
        timings["ecriture_parquet_s"] = round(time.perf_counter() - tp, 3)
        files_pq = [f for f in Path(args.parquet_out).rglob("*.parquet")]
        parquet_info = {"path": str(args.parquet_out), "files": len(files_pq),
                        "prepared_bytes": int(sum(f.stat().st_size for f in files_pq)),
                        "source_bytes": int(sum(Path(f).stat().st_size for f in args.input))}
        print(f"Parquet : {parquet_info['prepared_bytes']} octets préparés pour {parquet_info['source_bytes']} "
              f"octets source ({timings['ecriture_parquet_s']} s)")
    if not report["mapping_plausible"]:
        print(f"ATTENTION : U_rms global = {report['global_u_rms_v']:.1f} V, association des canaux à vérifier.")

    plans = {"traitement_A": feats}
    if not args.no_datamining:
        t1 = time.perf_counter()
        dm_df = ukdale_datamining_spark(feats, args.history_minutes, ("file",))
        plans["traitement_B"] = dm_df
        dm = to_pandas(dm_df, time_cols=())
        timings["traitement_B_s"] = round(time.perf_counter() - t1, 3)
        dm.drop(columns=[] if multi else ["file"]).to_csv(out / "ukdale_datamining.csv", index=False)
        print(f"B : {len(dm)} fenêtres ({int(dm['is_missing_window'].sum())} manquantes) -> "
              f"{out / 'ukdale_datamining.csv'}  ({timings['traitement_B_s']} s)")

    diag = run_diagnostics(spark, plans)
    write_diagnostics(diag, out, "ukdale")
    print(f"Journal : {diag['jobs']} jobs, {diag['stages']} étapes, {diag['tasks_total']} tâches "
          f"-> {out / 'ukdale_spark_diagnostics.json'}")
    (out / "ukdale_spark_run.json").write_text(
        json.dumps({"spark": spark_conf_snapshot(spark), "preaggregate": args.preaggregate,
                    "timings_local": timings, "parquet": parquet_info,
                    "note": "durées indicatives (machine locale) ; les benchmarks sont l'objet de J4"},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    spark.stop()


if __name__ == "__main__":
    main()
