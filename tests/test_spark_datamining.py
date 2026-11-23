"""Équivalence Python / PySpark : traitement B (variation, moyenne historique pondérée, grille complète).

On isole le traitement B : le MÊME tableau du traitement A (pandas) alimente la référence
(src.datamining_features) et la version Spark (src.datamining_spark), puis `compare_results`
vérifie clés, nombre de lignes, colonnes (même ordre) et valeurs (tolérance J1).
Un test de bout en bout enchaîne ensuite A puis B des deux côtés à partir d'un CSV.
"""
import numpy as np
import pandas as pd
import pytest
from pyspark.sql import functions as F

from src.common import compare_results
from src.datamining_features import metropt3_datamining, ukdale_datamining
from src.datamining_spark import metropt3_datamining_spark, ukdale_datamining_spark
from src.metropt3_reference import ANALOG_VARS, compute_features
from src.metropt3_spark import compute_features_spark
from src.spark_common import to_pandas

from .test_metropt3 import ORIGIN, make_frame, write_csv

STEP = pd.Timedelta(minutes=5)


# --------------------------------------------------------------------------- outils
def to_spark(spark, pdf: pd.DataFrame, time_cols=("window_start",)):
    """pandas -> Spark sans ambiguïté de fuseau : les datetime passent par du texte puis `to_timestamp`
    (session en UTC), jamais par la conversion implicite des datetime naïfs."""
    p = pdf.copy()
    for c in time_cols:
        if c in p.columns:
            p[c] = pd.to_datetime(p[c]).dt.strftime("%Y-%m-%d %H:%M:%S")
    df = spark.createDataFrame(p)
    for c in time_cols:
        if c in df.columns:
            df = df.withColumn(c, F.to_timestamp(F.col(c), "yyyy-MM-dd HH:mm:ss"))
    return df


def metropt_features(n_windows=60, missing=(), seed=0, nan_cells=()):
    """Tableau du traitement A MetroPT-3 sur une grille de 5 min, avec des fenêtres absentes."""
    rng = np.random.default_rng(seed)
    keep = [k for k in range(n_windows) if k not in set(missing)]
    f = pd.DataFrame({"window_start": [ORIGIN + k * STEP for k in keep],
                      "n": rng.integers(20, 33, len(keep)).astype("int64")})
    for v in ANALOG_VARS[:3]:
        f[f"{v}_mean"] = rng.normal(50, 4, len(keep))
        f[f"{v}_max"] = f[f"{v}_mean"] + 1.0
        f[f"{v}_std_pop"] = rng.uniform(0, 2, len(keep))
    for row, col in nan_cells:
        f.loc[row, col] = np.nan
    return f


def check_metropt(spark, feats, **kw):
    ref = metropt3_datamining(feats, **kw)
    res = to_pandas(metropt3_datamining_spark(to_spark(spark, feats), **kw))
    compare_results(res, ref, ["window_start"])
    return res


def ukdale_features(n_windows=40, missing=(), seed=0, last_incomplete=True):
    rng = np.random.default_rng(seed)
    idx = [k for k in range(n_windows) if k not in set(missing)]
    n = np.full(len(idx), 16000, dtype="int64")
    if last_incomplete:
        n[-1] = 9173
    return pd.DataFrame({
        "window_index": np.array(idx, dtype="int64"),
        "window_start_s": np.array(idx, dtype=float),
        "window_start_utc": pd.to_datetime(1363392000 + np.array(idx), unit="s").strftime("%Y-%m-%d %H:%M:%S"),
        "n_samples": n,
        "is_complete": n == 16000,
        "i_rms": rng.normal(1.7, 0.01, len(idx)),
        "u_rms": rng.normal(243, 0.3, len(idx)),
        "p_mean": rng.normal(400, 3, len(idx)),
    })


def check_ukdale(spark, feats, **kw):
    ref = ukdale_datamining(feats, **kw)
    sdf = to_spark(spark, feats, time_cols=()).withColumn("file", F.lit("f.flac"))
    res = to_pandas(ukdale_datamining_spark(sdf, partition_cols=("file",), **kw), time_cols=()).drop(columns="file")
    compare_results(res, ref, ["window_index"])
    return res


# ------------------------------------------------------------------- MetroPT-3 : B
def test_metropt3_default_history_is_previous_window(spark):
    """5 min avec des fenêtres de 5 min : l'historique = la fenêtre précédente (point ouvert 1 de audit_rules.md)."""
    res = check_metropt(spark, metropt_features(30))
    assert np.allclose(res["TP2_mean_hist_mean"].iloc[1:], res["TP2_mean"].iloc[:-1], rtol=1e-12, atol=0)


@pytest.mark.parametrize("minutes", [10.0, 15.0, 25.0])
def test_metropt3_longer_history_with_gaps(spark, minutes):
    feats = metropt_features(60, missing=(5, 6, 7, 30, 44), seed=2)
    res = check_metropt(spark, feats, history_minutes=minutes)
    assert res["is_missing_window"].sum() == 5 and len(res) == 60  # grille complète, aucune ligne supprimée


def test_metropt3_missing_windows_stay_visible_and_are_not_filled(spark):
    res = check_metropt(spark, metropt_features(20, missing=(4, 5)))
    gap = res[res["is_missing_window"]]
    assert list(gap["n"]) == [0, 0] and gap["TP2_mean"].isna().all()
    # variation vide si la fenêtre courante ou la précédente est absente
    assert res.loc[3, "TP2_mean_variation"] == pytest.approx(res.loc[3, "TP2_mean"] - res.loc[2, "TP2_mean"])
    assert np.isnan(res.loc[4, "TP2_mean_variation"]) and np.isnan(res.loc[5, "TP2_mean_variation"])
    assert np.isnan(res.loc[6, "TP2_mean_variation"]) and bool(res.loc[6, "prev_window_missing"])


def test_metropt3_history_is_duration_not_row_count(spark):
    """Un trou ne décale pas l'historique : avec h = 3 fenêtres et 2 fenêtres absentes, hist_n_windows < 3."""
    feats = metropt_features(12, missing=(5, 6))
    res = check_metropt(spark, feats, history_minutes=15.0)
    assert res.loc[7, "hist_n_windows"] == 1 and not res.loc[7, "hist_complete"]
    assert res.loc[9, "hist_n_windows"] == 2 and res.loc[10, "hist_n_windows"] == 3 and res.loc[10, "hist_complete"]


def test_metropt3_history_mean_is_weighted_by_measurement_count(spark):
    f = pd.DataFrame({"window_start": [ORIGIN + k * STEP for k in range(4)], "n": [10, 30, 20, 5],
                      "TP2_mean": [1.0, 5.0, 9.0, 0.0]})
    res = check_metropt(spark, f, history_minutes=10.0)
    assert res.loc[2, "TP2_mean_hist_mean"] == pytest.approx((1 * 10 + 5 * 30) / 40)  # pas (1+5)/2 = 3


def test_metropt3_empty_indicator_is_not_counted_as_zero(spark):
    feats = metropt_features(10, nan_cells=[(3, "TP2_mean")], seed=5)
    res = check_metropt(spark, feats, history_minutes=10.0)
    assert np.isnan(res.loc[3, "TP2_mean_variation"]) and np.isnan(res.loc[4, "TP2_mean_variation"])
    assert res.loc[4, "TP2_mean_hist_mean"] == pytest.approx(feats.loc[2, "TP2_mean"])  # fenêtre 3 ignorée, pas zéro


def test_metropt3_no_future_leak(spark):
    feats = metropt_features(30, seed=1)
    a = to_pandas(metropt3_datamining_spark(to_spark(spark, feats), history_minutes=15.0))
    feats2 = feats.copy()
    feats2.loc[25, "TP2_mean"] += 1000.0
    b = to_pandas(metropt3_datamining_spark(to_spark(spark, feats2), history_minutes=15.0))
    pd.testing.assert_frame_equal(a.iloc[:25].reset_index(drop=True), b.iloc[:25].reset_index(drop=True))


def test_metropt3_variables_subset_and_validation(spark):
    check_metropt(spark, metropt_features(20, missing=(3,)), variables=["TP2"])
    with pytest.raises(ValueError):  # 7 min n'est pas un multiple de 5 min : même rejet que la référence
        metropt3_datamining_spark(to_spark(spark, metropt_features(10)), history_minutes=7.0)
    bad = metropt_features(10)
    bad.loc[3, "window_start"] += pd.Timedelta("1min")
    with pytest.raises(ValueError):
        metropt3_datamining_spark(to_spark(spark, bad))


def test_metropt3_end_to_end_csv_to_datamining(spark, tmp_path):
    """Bout en bout : CSV -> A -> B, Python contre Spark, avec un trou de 40 minutes dans les mesures."""
    ts = list(ORIGIN + pd.to_timedelta(np.arange(0, 3000, 10), unit="s")) + \
         list(ORIGIN + pd.to_timedelta(np.arange(5400, 9000, 10), unit="s"))
    df = make_frame(ts, seed=7)
    path = write_csv(df, tmp_path / "m.csv")
    ref_a = compute_features(path, ANALOG_VARS, chunksize=97)
    ref = metropt3_datamining(ref_a, history_minutes=15.0)
    res = to_pandas(metropt3_datamining_spark(compute_features_spark(spark, path, ANALOG_VARS), history_minutes=15.0))
    compare_results(res, ref, ["window_start"])
    assert ref["is_missing_window"].sum() > 0


# -------------------------------------------------------------------- UK-DALE : B
def test_ukdale_default_history_is_300_windows(spark):
    """5 min = 300 fenêtres d'1 s : les 300 premières lignes ont un historique incomplet."""
    res = check_ukdale(spark, ukdale_features(700, missing=(10, 11, 400)))
    assert not res["hist_complete"].iloc[:300].any()
    assert res.loc[350, "hist_n_windows"] == 300 and res.loc[450, "hist_n_windows"] == 299  # le trou en 400 compte


@pytest.mark.parametrize("minutes", [0.05, 0.1])
def test_ukdale_short_history_with_gaps(spark, minutes):
    res = check_ukdale(spark, ukdale_features(40, missing=(3, 4, 20), seed=3), history_minutes=minutes)
    assert len(res) == 40 and res["is_missing_window"].sum() == 3
    assert not res.loc[res["is_missing_window"], "is_complete"].any()  # fenêtre manquante : is_complete = False


def test_ukdale_incomplete_last_window_is_kept(spark):
    res = check_ukdale(spark, ukdale_features(30, last_incomplete=True), history_minutes=0.1)
    assert res["n_samples"].iloc[-1] == 9173 and not res["is_complete"].iloc[-1]


def test_ukdale_two_files_are_independent_series(spark):
    """Plusieurs fichiers : chaque fichier est une série indépendante (partitionBy file)."""
    a, b = ukdale_features(30, missing=(5,), seed=1), ukdale_features(25, missing=(8, 9), seed=2)
    sdf = to_spark(spark, a, ()).withColumn("file", F.lit("a")).unionByName(
        to_spark(spark, b, ()).withColumn("file", F.lit("b")))
    res = to_pandas(ukdale_datamining_spark(sdf, 0.1, ("file",)), time_cols=())
    for name, feats in (("a", a), ("b", b)):
        part = res[res["file"] == name].drop(columns="file")
        compare_results(part, ukdale_datamining(feats, 0.1), ["window_index"])
