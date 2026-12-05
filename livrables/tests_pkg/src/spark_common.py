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


def run_diagnostics(spark, dataframes: dict | None = None) -> dict:
    """Journal exploitable d'une exécution (point de contrôle J3 du guide) : plans physiques, nombre d'échanges
    (shuffles), partitions, et jobs / étapes / tâches réellement exécutés dans la session.

    `dataframes` : {nom: DataFrame} dont on enregistre le plan « formatted ». À appeler après les actions,
    avant `spark.stop()`. Les volumes d'octets échangés ne sont pas dans cette API : ils sont dans l'interface
    Spark (port 4040) pendant l'exécution, ou dans l'API REST ; ils seront relevés en J4.
    """
    import contextlib
    import io

    plans, exchanges, partitions = {}, {}, {}
    for name, df in (dataframes or {}).items():
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            df.explain(mode="formatted")
        plans[name] = buf.getvalue()
        exchanges[name] = plans[name].count("Exchange")
        partitions[name] = df.rdd.getNumPartitions()

    tracker = spark.sparkContext.statusTracker()
    jobs, stages = [], {}
    for jid in sorted(tracker.getJobIdsForGroup(None)):
        info = tracker.getJobInfo(jid)
        if info is None:
            continue
        jobs.append({"job_id": jid, "status": info.status, "stage_ids": list(info.stageIds)})
        for sid in info.stageIds:
            st = tracker.getStageInfo(sid)
            if st is not None:
                stages[sid] = {"stage_id": sid, "name": st.name, "tasks": st.numTasks,
                               "completed_tasks": st.numCompletedTasks, "failed_tasks": st.numFailedTasks}
    stage_list = [stages[k] for k in sorted(stages)]
    return {
        "io_metrics": _rest_io_metrics(spark),
        "task_times": _rest_task_times(spark),
        "shuffle_partitions_conf": spark.conf.get("spark.sql.shuffle.partitions"),
        "aqe_enabled": spark.conf.get("spark.sql.adaptive.enabled"),
        "default_parallelism": spark.sparkContext.defaultParallelism,
        "jobs": len(jobs),
        "stages": len(stage_list),
        "tasks_total": sum(s["tasks"] for s in stage_list),
        "tasks_failed": sum(s["failed_tasks"] for s in stage_list),
        "exchanges_in_plan": exchanges,
        "partitions_of_result": partitions,
        "stage_details": stage_list,
        "plans": plans,
    }


def write_diagnostics(diag: dict, outdir, prefix: str) -> None:
    """Écrit <prefix>_spark_diagnostics.json (chiffres) et <prefix>_spark_plans.txt (plans lisibles)."""
    import json

    outdir = Path(outdir)
    plans = diag.pop("plans", {})
    (outdir / f"{prefix}_spark_diagnostics.json").write_text(
        json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    text = "".join(f"===== {n} =====\n{p}\n" for n, p in plans.items())
    (outdir / f"{prefix}_spark_plans.txt").write_text(text, encoding="utf-8")


def _rest_io_metrics(spark) -> dict | None:
    """Octets lus, écrits, échangés (shuffle) et débordés sur disque, sommés sur toutes les étapes de la session.
    Source : API REST de l'interface Spark (local, port 4040). None si l'interface est indisponible."""
    import json
    import urllib.request

    try:
        sc = spark.sparkContext
        url = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/stages?withSummaries=false"
        with urllib.request.urlopen(url, timeout=10) as r:
            stages = json.loads(r.read().decode("utf-8"))
    except Exception:
        return None
    keys = {"input_bytes": "inputBytes", "output_bytes": "outputBytes", "shuffle_read_bytes": "shuffleReadBytes",
            "shuffle_write_bytes": "shuffleWriteBytes", "spill_memory_bytes": "memoryBytesSpilled",
            "spill_disk_bytes": "diskBytesSpilled"}
    out = {k: int(sum(st.get(v, 0) for st in stages)) for k, v in keys.items()}
    out["executor_run_s"] = round(sum(st.get("executorRunTime", 0) for st in stages) / 1000.0, 3)
    out["stages_seen"] = len(stages)
    return out


def _rest_task_times(spark) -> dict | None:
    """Distribution des durées de tâches (ms) par étape : quantiles 0, 25, 50, 75, 100 % de `executorRunTime`
    (API REST, endpoint taskSummary). Résumé : étape la plus lourde (somme des durées), rapport max/médiane (asymétrie)."""
    import json
    import urllib.request

    try:
        sc = spark.sparkContext
        base = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/stages"
        with urllib.request.urlopen(base, timeout=10) as r:
            stages = json.loads(r.read().decode("utf-8"))
    except Exception:
        return None
    per_stage = []
    for st in stages:
        n = st.get("numCompleteTasks", 0)
        if n < 2:
            continue
        try:
            url = f"{base}/{st['stageId']}/{st['attemptId']}/taskSummary?quantiles=0.0,0.25,0.5,0.75,1.0"
            with urllib.request.urlopen(url, timeout=10) as r:
                q = json.loads(r.read().decode("utf-8")).get("executorRunTime")
        except Exception:
            continue
        if q:
            per_stage.append(dict(stage_id=st["stageId"], tasks=n, total_ms=int(st.get("executorRunTime", 0)),
                                  quantiles_ms=[float(x) for x in q],
                                  skew_max_over_median=round(q[4] / q[2], 2) if q[2] else None))
    if not per_stage:
        return None
    heavy = max(per_stage, key=lambda x: x["total_ms"])
    return dict(heaviest_stage=heavy, stages=per_stage)
