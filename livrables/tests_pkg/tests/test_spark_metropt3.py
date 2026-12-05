"""Équivalence Python / PySpark : MetroPT-3, traitement A (fenêtres de 5 minutes).

Chaque test écrit un CSV synthétique, exécute la référence Python (src.metropt3_reference, lecture
par blocs) ET la version Spark (src.metropt3_spark), puis compare avec `compare_results` :
mêmes clés, même nombre de lignes, valeurs proches (|v - r| <= 1e-9 + 1e-9 |r|, r = référence Python).
"""
import hashlib

import numpy as np
import pandas as pd
import pytest

from src.common import compare_results
from src.metropt3_reference import ANALOG_VARS, BINARY_VARS, compute_features
from src.metropt3_spark import compute_features_spark
from src.spark_common import to_pandas

from .test_metropt3 import ORIGIN, make_frame, regular, write_csv, write_raw


# --------------------------------------------------------------------------- outils
def run_python(path, variables=None, chunksize=10**6):
    rep = {}
    feats = compute_features(path, variables or ANALOG_VARS, chunksize=chunksize, report=rep)
    f = feats.copy()
    f["window_start"] = pd.to_datetime(f["window_start"])
    return f, rep


def run_spark(spark, path, variables=None, with_report=True):
    rep = {} if with_report else None
    feats = compute_features_spark(spark, path, variables or ANALOG_VARS, report=rep)
    return to_pandas(feats), rep


def assert_equivalent(spark, df, tmp_path, variables=None, chunksize=10**6, us=False):
    path = write_csv(df, tmp_path / "metropt3.csv", us=us)
    ref, ref_rep = run_python(path, variables, chunksize)
    res, rep = run_spark(spark, path, variables)
    compare_results(res, ref, ["window_start"])
    # effectifs et compteurs de qualité identiques
    for k in ("rows_read", "rows_bad_timestamp", "non_monotonic_steps", "adjacent_duplicate_timestamps",
              "invalid_or_missing", "binary_out_of_domain", "timestamp_format",
              "first_timestamp", "last_timestamp", "windows", "excluded_total"):
        assert rep[k] == ref_rep[k], k
    return res, rep


# ------------------------------------------------------------------------ les tests
def test_worked_example_five_minutes(spark, tmp_path):
    """Exemple pédagogique (65, 67, 66, 70, 72) : n = 5, moyenne 68, max 72, écart-type 2,61 (diviseur n)."""
    df = make_frame(regular(5, step_s=60))
    df["TP2"] = [65.0, 67.0, 66.0, 70.0, 72.0]
    res, _ = assert_equivalent(spark, df, tmp_path)
    row = res.iloc[0]
    assert len(res) == 1 and row["n"] == 5 and row["TP2_mean"] == 68.0 and row["TP2_max"] == 72.0
    assert row["TP2_std_pop"] == pytest.approx(np.sqrt(6.8))
    assert row["TP2_std_pop"] != pytest.approx(np.std([65, 67, 66, 70, 72], ddof=1))  # pas l'écart-type d'échantillon


def test_window_starting_exactly_on_a_boundary(spark, tmp_path):
    ts = ["2020-02-01 10:00:00", "2020-02-01 10:04:59", "2020-02-01 10:05:00"]
    res, _ = assert_equivalent(spark, make_frame(ts), tmp_path)
    assert list(res["window_start"]) == [pd.Timestamp("2020-02-01 10:00:00"), pd.Timestamp("2020-02-01 10:05:00")]
    assert list(res["n"]) == [2, 1]  # 10:05:00 ouvre la fenêtre suivante (borne basse incluse)


@pytest.mark.parametrize("shuffle_partitions", [1, 7, 64])
def test_result_does_not_depend_on_shuffle_partitions(spark, tmp_path, shuffle_partitions):
    spark.conf.set("spark.sql.shuffle.partitions", shuffle_partitions)
    rng = np.random.default_rng(5)
    ts = ORIGIN + pd.to_timedelta(np.cumsum(rng.integers(8, 14, 3000)), unit="s")
    df = make_frame(ts, seed=1)
    assert_equivalent(spark, df, tmp_path, variables=ANALOG_VARS + BINARY_VARS, chunksize=500)


@pytest.mark.parametrize("max_partition_bytes", [4_096, 20_000])
def test_window_cut_between_input_partitions_is_rebuilt(spark, tmp_path, max_partition_bytes):
    """Équivalent Spark du « bloc coupé » : le fichier est lu en plusieurs partitions et une fenêtre
    à cheval sur deux partitions doit être recombinée (exemple du guide : [60, 62] + [64, 66, 68] -> 64, pas 63,5)."""
    spark.conf.set("spark.sql.files.maxPartitionBytes", max_partition_bytes)
    df = make_frame(regular(2000, start=pd.Timestamp("2020-02-01 10:02:30")), seed=3)
    path = write_csv(df, tmp_path / "metropt3.csv")
    from src.metropt3_spark import read_metropt3

    parts = read_metropt3(spark, path)[0].rdd.getNumPartitions()
    assert parts > 1, "le fichier doit être lu en plusieurs partitions pour que le test ait un sens"
    assert_equivalent(spark, df, tmp_path)


def test_weighted_mean_not_mean_of_means(spark, tmp_path):
    """Exemple du guide §9 : deux partitions dans la même fenêtre -> moyenne 64 (320/5), pas 63,5."""
    spark.conf.set("spark.sql.files.maxPartitionBytes", 4_096)
    df = make_frame(regular(5, step_s=10))
    df["TP2"] = [60.0, 62.0, 64.0, 66.0, 68.0]
    res, _ = assert_equivalent(spark, df, tmp_path)
    assert res["TP2_mean"].iloc[0] == 64.0 and res["n"].iloc[0] == 5


def test_last_incomplete_window_is_kept_with_its_real_count(spark, tmp_path):
    res, _ = assert_equivalent(spark, make_frame(regular(65)), tmp_path)  # 650 s : 2 fenêtres pleines + 5 lignes
    assert len(res) == 3 and res["n"].iloc[-1] == 5 and res["n"].sum() == 65


def test_periods_without_observations_are_not_filled_or_dropped(spark, tmp_path):
    ts = list(pd.date_range("2020-02-01 10:00:00", periods=10, freq="30s")) + \
         list(pd.date_range("2020-02-01 10:25:00", periods=10, freq="30s"))
    res, _ = assert_equivalent(spark, make_frame(ts), tmp_path)
    assert list(res["window_start"]) == [pd.Timestamp("2020-02-01 10:00:00"), pd.Timestamp("2020-02-01 10:25:00")]
    assert res["n"].min() > 0  # aucune fenêtre vide inventée


def test_duplicates_are_kept_and_counted_not_removed(spark, tmp_path):
    df = make_frame(regular(6))
    df = pd.concat([df, df.iloc[[2]], df.iloc[[2]]]).sort_values("timestamp", kind="stable").reset_index(drop=True)
    res, rep = assert_equivalent(spark, df, tmp_path)
    assert res["n"].sum() == 8 and rep["adjacent_duplicate_timestamps"] == 2


def test_invalid_sensor_values_are_excluded_from_that_variable_only(spark, tmp_path):
    df = make_frame(regular(60)).astype({"TP2": object})
    df.loc[3, "TP2"] = "abc"
    df.loc[5, "TP2"] = np.nan
    df.loc[7, "TP2"] = "NaN"  # texte « NaN » : doit rester manquant, pas contaminer la moyenne
    res, rep = assert_equivalent(spark, df, tmp_path)
    assert rep["invalid_or_missing"]["TP2"] == 3 and rep["invalid_or_missing"]["TP3"] == 0
    assert res["n"].sum() == 60  # la ligne reste comptée ; seule TP2 ignore la valeur
    assert res["TP2_mean"].notna().all()


def test_unreadable_timestamp_rows_are_excluded_and_reported(spark, tmp_path):
    df = make_frame(regular(20))
    raw = df.copy()
    raw["timestamp"] = raw["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    raw.loc[4, "timestamp"] = "not a date"
    path = write_raw(raw, tmp_path / "bad_ts.csv")
    ref, ref_rep = run_python(path, chunksize=6)
    res, rep = run_spark(spark, path)
    compare_results(res, ref, ["window_start"])
    assert rep["rows_read"] == 20 and rep["rows_bad_timestamp"] == 1 and res["n"].sum() == 19
    assert rep["excluded_total"] == ref_rep["excluded_total"] == 1


def test_out_of_order_rows_give_the_same_result_and_are_reported(spark, tmp_path):
    df = make_frame(regular(300), seed=2)
    shuffled = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    _, rep = assert_equivalent(spark, shuffled, tmp_path)
    assert rep["non_monotonic_steps"] > 0


def test_constant_window_has_exactly_zero_std(spark, tmp_path):
    df = make_frame(regular(30))
    df["TP2"] = -0.012
    res, _ = assert_equivalent(spark, df, tmp_path)
    assert res["TP2_std_pop"].iloc[0] <= 1e-12


def test_numerically_stable_with_large_offset_and_small_variation(spark, tmp_path):
    df = make_frame(regular(500), seed=4)
    df["TP3"] = 1e6 + np.random.default_rng(9).normal(0, 1e-3, len(df))
    assert_equivalent(spark, df, tmp_path)


def test_variable_entirely_invalid_in_a_window_gives_empty_stats_not_zero(spark, tmp_path):
    df = make_frame(regular(60)).astype({"TP3": object})
    df.loc[0:29, "TP3"] = "x"  # toute la première fenêtre
    res, _ = assert_equivalent(spark, df, tmp_path)
    first = res.iloc[0]
    assert first["n"] == 30 and np.isnan(first["TP3_mean"]) and np.isnan(first["TP3_max"])


def test_iso_and_month_first_formats_give_identical_results(spark, tmp_path):
    df = make_frame(regular(100, start=pd.Timestamp("2020-02-01 00:00:00")))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a, rep_a = assert_equivalent(spark, df, tmp_path / "a")
    b, rep_b = assert_equivalent(spark, df, tmp_path / "b", us=True)
    pd.testing.assert_frame_equal(a, b)
    assert rep_a["timestamp_format"] != rep_b["timestamp_format"]
    assert rep_b["first_timestamp"].startswith("2020-02-01")  # lu mois/jour, pas jour/mois


def test_single_observation_window_has_zero_std_and_exact_stats(spark, tmp_path):
    ts = ["2020-02-01 10:00:00", "2020-02-01 10:04:59", "2020-02-01 10:05:00"]
    df = make_frame(ts)
    res, _ = assert_equivalent(spark, df, tmp_path)
    last = res.iloc[-1]
    assert last["n"] == 1 and last["TP2_std_pop"] == 0.0 and last["TP2_mean"] == pytest.approx(df["TP2"].iloc[-1], rel=1e-12)


def test_original_data_file_is_never_modified(spark, tmp_path):
    path = write_csv(make_frame(regular(100)), tmp_path / "orig.csv")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    run_spark(spark, path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
