"""Utilitaires communs à la version PySpark (jalon J3).

La version Spark applique EXACTEMENT les règles de la référence Python (audit_rules.md) :
fenêtres alignées sur des bornes fixes, écart-type de population, fenêtres vides jamais
remplies, tolérance |v - r| <= 1e-9 + 1e-9 |r| (r = référence Python).

Réglages de session qui comptent pour l'équivalence :
- fuseau UTC : les horodatages du CSV n'ont pas de fuseau et sont utilisés tels quels ;
- ANSI désactivé : une valeur illisible devient NULL (comme pd.to_numeric(errors="coerce"))
  au lieu de faire échouer le job (Spark 4 : ANSI activé par défaut) ;
- timeParserPolicy=CORRECTED : un horodatage illisible devient NULL, sans exception.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

TS_OUT_FORMAT = "yyyy-MM-dd HH:mm:ss"


def get_spark(
    master: str = "local[*]",
    shuffle_partitions: int = 16,
    driver_memory: str = "4g",
    app_name: str = "bigdata-j3",
    aqe: bool = False,
    ui: bool = True,
    extra_conf: dict | None = None,
):
    """Crée (ou récupère) la session Spark locale.

    `master` ("local[1]", "local[2]", "local[4]"...) et `shuffle_partitions` sont les deux
    paramètres que J4 fera varier. AQE est désactivé par défaut pour que
    `spark.sql.shuffle.partitions` ait un effet réel et mesurable.
    """
    # Les workers Python doivent utiliser le même interpréteur que le driver (surtout sous Windows).
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    from pyspark.sql import SparkSession

    b = (
        SparkSession.builder.master(master)
        .appName(app_name)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.ansi.enabled", "false")
        .config("spark.sql.legacy.timeParserPolicy", "CORRECTED")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "true" if aqe else "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.ui.enabled", "true" if ui else "false")
        .config("spark.ui.showConsoleProgress", "false")
    )
    for k, v in (extra_conf or {}).items():
        b = b.config(k, str(v))
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def spark_path(p: str | Path) -> str:
    """Chemin lisible par Spark : absolu, avec des « / » (les « \\ » de Windows sont des échappements de glob)."""
    return str(Path(p).resolve()).replace("\\", "/")


def to_pandas(df, time_cols: tuple[str, ...] = ("window_start",)) -> pd.DataFrame:
    """DataFrame Spark -> pandas. Les colonnes temporelles sont formatées en texte
    « AAAA-MM-JJ hh:mm:ss » côté Spark puis relues en datetime64[ns] : aucune dépendance au
    fuseau ni à la version de pandas."""
    from pyspark.sql import functions as F

    present = [c for c in time_cols if c in df.columns]
    for c in present:
        df = df.withColumn(c, F.date_format(F.col(c), TS_OUT_FORMAT))
    pdf = df.toPandas()
    for c in present:
        pdf[c] = pd.to_datetime(pdf[c]).astype("datetime64[ns]")
    return pdf


def spark_conf_snapshot(spark) -> dict:
    """Réglages utiles à consigner avec chaque exécution (traçabilité, base du benchmark J4)."""
    keys = [
        "spark.master",
        "spark.sql.shuffle.partitions",
        "spark.sql.adaptive.enabled",
        "spark.driver.memory",
        "spark.sql.session.timeZone",
        "spark.sql.ansi.enabled",
        "spark.default.parallelism",
    ]
    snap = {k: spark.conf.get(k, None) for k in keys}
    snap["spark_version"] = spark.version
    snap["defaultParallelism"] = spark.sparkContext.defaultParallelism
    return snap
