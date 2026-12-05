"""Journal d'exécution Spark (plans, étapes, tâches) : point de contrôle J3 du guide."""
import json

import pandas as pd

from src.spark_common import run_diagnostics, write_diagnostics


def test_run_diagnostics_reports_plan_stages_and_tasks(spark, tmp_path):
    spark.conf.set("spark.sql.shuffle.partitions", 4)
    df = spark.createDataFrame(pd.DataFrame({"k": [1, 2, 1, 2, 3] * 20, "v": range(100)}))
    agg = df.groupBy("k").sum("v")
    assert len(agg.toPandas()) == 3
    diag = run_diagnostics(spark, {"agg": agg})
    assert diag["shuffle_partitions_conf"] == "4"
    assert diag["jobs"] >= 1 and diag["stages"] >= 2 and diag["tasks_total"] >= 2
    assert diag["tasks_failed"] == 0
    assert diag["exchanges_in_plan"]["agg"] >= 1   # un groupBy provoque un échange (shuffle)
    assert "HashAggregate" in diag["plans"]["agg"]
    write_diagnostics(diag, tmp_path, "t")
    saved = json.loads((tmp_path / "t_spark_diagnostics.json").read_text(encoding="utf-8"))
    assert saved["tasks_total"] == diag["tasks_total"] and "plans" not in saved
    assert "HashAggregate" in (tmp_path / "t_spark_plans.txt").read_text(encoding="utf-8")
