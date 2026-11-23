"""Équivalence Python / PySpark sur les VRAIS fichiers : Spark est comparé aux résultats de référence de J2
(`results/<dataset>/*.csv` et rapports de qualité), produits par les scripts Python sur ces mêmes données.

Ces tests sont ignorés si les données ou les résultats de J2 sont absents. Ils sont plus lents que les
autres (lecture de 218 Mo de CSV et d'une heure de FLAC) : pour les exclure,
    python -m pytest -k "not real_data"
"""
import json

import pandas as pd
import pytest

from src.common import DATA_DIR, RESULTS_DIR, compare_results
from src.datamining_spark import metropt3_datamining_spark, ukdale_datamining_spark
from src.metropt3_reference import ANALOG_VARS
from src.metropt3_spark import compute_features_spark as metropt_a
from src.spark_common import to_pandas
from src.ukdale_reference import read_calibration
from src.ukdale_spark import compute_features_spark as ukdale_a

METRO_CSV = DATA_DIR / "metropt3" / "MetroPT3(AirCompressor).csv"
UK_FLACS = sorted((DATA_DIR / "ukdale").glob("vi-*.flac"))
UK_CAL = DATA_DIR / "ukdale" / "calibration_house_1.cfg"
M_FEATS = RESULTS_DIR / "metropt3" / "metropt3_features.csv"
M_DM = RESULTS_DIR / "metropt3" / "metropt3_datamining.csv"
M_QR = RESULTS_DIR / "metropt3" / "metropt3_quality_report.json"
U_FEATS = RESULTS_DIR / "ukdale" / "ukdale_features.csv"
U_DM = RESULTS_DIR / "ukdale" / "ukdale_datamining.csv"

need_metro = pytest.mark.skipif(
    not (METRO_CSV.exists() and M_FEATS.exists()), reason="MetroPT-3 ou ses résultats J2 absents")
need_uk = pytest.mark.skipif(
    not (UK_FLACS and UK_CAL.exists() and U_FEATS.exists()), reason="UK-DALE ou ses résultats J2 absents")


def read_ref(path, time_cols=("window_start",)):
    # round_trip : relecture exacte des flottants écrits par la référence (le lecteur rapide de pandas
    # peut différer d'1 ulp)
    ref = pd.read_csv(path, float_precision="round_trip")
    for c in time_cols:
        if c in ref.columns:
            ref[c] = pd.to_datetime(ref[c]).astype("datetime64[ns]")
    return ref


@pytest.fixture(scope="module")
def metro_feats(spark):
    rep = {}
    feats = metropt_a(spark, METRO_CSV, ANALOG_VARS, report=rep)
    return feats, rep


@need_metro
def test_real_data_metropt3_treatment_a_matches_j2(metro_feats):
    feats, _ = metro_feats
    compare_results(to_pandas(feats), read_ref(M_FEATS), ["window_start"])


@need_metro
@pytest.mark.skipif(not M_QR.exists(), reason="rapport de qualité J2 absent")
def test_real_data_metropt3_quality_report_matches_j2(metro_feats):
    _, rep = metro_feats
    ref = json.loads(M_QR.read_text(encoding="utf-8"))
    # Un rapport J2 produit par une version plus ancienne du code peut ne pas avoir tous les champs :
    # on compare ceux qu'il contient, et excluded_total est déduit des compteurs s'il manque.
    if "excluded_total" not in ref and "invalid_or_missing" in ref:
        ref["excluded_total"] = ref.get("rows_bad_timestamp", 0) + sum(ref["invalid_or_missing"].values())
    keys = ("rows_read", "rows_bad_timestamp", "non_monotonic_steps", "adjacent_duplicate_timestamps",
            "invalid_or_missing", "binary_out_of_domain", "timestamp_format",
            "first_timestamp", "last_timestamp", "windows", "excluded_total")
    compared = [k for k in keys if k in ref]
    assert len(compared) >= 8, f"rapport J2 trop incomplet : {sorted(ref)}"
    for k in compared:
        assert rep[k] == ref[k], k


@need_metro
@pytest.mark.skipif(not M_DM.exists(), reason="résultats B de J2 absents")
def test_real_data_metropt3_treatment_b_matches_j2(metro_feats):
    feats, _ = metro_feats
    res = to_pandas(metropt3_datamining_spark(feats))
    compare_results(res, read_ref(M_DM), ["window_start"])


@need_uk
@pytest.mark.parametrize("preaggregate", [False, True])
def test_real_data_ukdale_treatment_a_matches_j2(spark, preaggregate):
    feats = ukdale_a(spark, UK_FLACS[0], read_calibration(UK_CAL), preaggregate=preaggregate)
    res = to_pandas(feats, time_cols=()).drop(columns="file")
    compare_results(res, read_ref(U_FEATS), ["window_index"])


@need_uk
@pytest.mark.skipif(not U_DM.exists(), reason="résultats B de J2 absents")
def test_real_data_ukdale_treatment_b_matches_j2(spark):
    feats = ukdale_a(spark, UK_FLACS[0], read_calibration(UK_CAL), preaggregate=True)
    res = to_pandas(ukdale_datamining_spark(feats, partition_cols=("file",)), time_cols=()).drop(columns="file")
    compare_results(res, read_ref(U_DM), ["window_index"])
