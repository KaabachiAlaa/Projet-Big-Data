"""Équivalence Python / PySpark : UK-DALE, traitement A (fenêtres d'1 seconde = 16 000 échantillons).

De vrais fichiers FLAC 24 bits synthétiques sont écrits, puis traités par la référence Python (lecture
par blocs) et par Spark (décodage distribué par `mapInPandas` + agrégation Spark SQL). Les deux modes
d'agrégation Spark (échantillons bruts / sommes partielles) sont testés.
"""
import hashlib

import numpy as np
import pandas as pd
import pytest

from src.common import compare_results
from src.datamining_features import ukdale_datamining
from src.datamining_spark import ukdale_datamining_spark
from src.spark_common import to_pandas
from src.ukdale_reference import compute_features
from src.ukdale_spark import build_blocks, compute_features_spark, quality_report

from .test_ukdale import CAL, W, random_raw, sine_raw, write_flac

sf = pytest.importorskip("soundfile")
MODES = [False, True]  # preaggregate


def raw24(n, seed=0):
    return random_raw(n, seed) & ~np.int32(0xFF)  # valeurs exactement représentables en 24 bits


def run_python(flac, window_size=W, max_seconds=None, blocksize=10 * W):
    rep = {}
    f = compute_features(flac, CAL, blocksize=blocksize, max_seconds=max_seconds, window_size=window_size, report=rep)
    return f, rep


def run_spark(spark, flacs, **kw):
    return to_pandas(compute_features_spark(spark, flacs, CAL, **kw), time_cols=())


def check(spark, flac, window_size=W, max_seconds=None, **kw):
    ref, _ = run_python(flac, window_size, max_seconds)
    res = run_spark(spark, flac, window_size=window_size, max_seconds=max_seconds, **kw).drop(columns="file")
    compare_results(res, ref, ["window_index"])
    return res


# ------------------------------------------------------------------------ les tests
@pytest.mark.parametrize("preaggregate", MODES)
def test_window_ending_exactly_on_a_boundary_leaves_no_phantom_window(spark, tmp_path, preaggregate):
    flac = write_flac(tmp_path / "vi-1363392000_236972.flac", raw24(2 * W))
    res = check(spark, flac, preaggregate=preaggregate)
    assert list(res["n_samples"]) == [W, W] and res["is_complete"].all()


@pytest.mark.parametrize("preaggregate", MODES)
@pytest.mark.parametrize("block_windows", [1, 2, 60])
def test_last_incomplete_window_is_kept_with_its_real_sample_count(spark, tmp_path, block_windows, preaggregate):
    flac = write_flac(tmp_path / "vi-1363392000_236972.flac", raw24(3 * W + 1_280))
    res = check(spark, flac, block_windows=block_windows, preaggregate=preaggregate)
    assert list(res["n_samples"]) == [W, W, W, 1_280]
    assert list(res["is_complete"]) == [True, True, True, False]


@pytest.mark.parametrize("preaggregate", MODES)
@pytest.mark.parametrize("num_tasks", [1, 5])
def test_result_does_not_depend_on_task_partitioning(spark, tmp_path, num_tasks, preaggregate):
    spark.conf.set("spark.sql.shuffle.partitions", 7)
    flac = write_flac(tmp_path / "vi-1363392000_236972.flac", raw24(7 * W + 4_321, seed=2))
    check(spark, flac, block_windows=2, num_tasks=num_tasks, preaggregate=preaggregate)


@pytest.mark.parametrize("preaggregate", MODES)
def test_other_window_size(spark, tmp_path, preaggregate):
    flac = write_flac(tmp_path / "vi-1363392000_1.flac", raw24(10_500, seed=4))
    res = check(spark, flac, window_size=1_000, block_windows=3, preaggregate=preaggregate)
    assert len(res) == 11 and res["n_samples"].iloc[-1] == 500


def test_excerpt_with_max_seconds_keeps_the_partial_last_window(spark, tmp_path):
    flac = write_flac(tmp_path / "vi-1363392000_1.flac", sine_raw(4 * W))
    res = check(spark, flac, max_seconds=2.5, block_windows=1)
    assert list(res["n_samples"]) == [W, W, 8_000]


def test_start_time_comes_from_the_file_name(spark, tmp_path):
    flac = write_flac(tmp_path / "vi-1363392000_236972.flac", sine_raw(2 * W))
    res = run_spark(spark, flac)
    assert list(res["window_start_utc"]) == ["2013-03-16 00:00:00", "2013-03-16 00:00:01"]


@pytest.mark.parametrize("preaggregate", MODES)
def test_known_signal_gives_expected_physical_values(spark, tmp_path, preaggregate):
    flac = write_flac(tmp_path / "vi-1363392000_1.flac", sine_raw(3 * W))
    res = run_spark(spark, flac, preaggregate=preaggregate)
    assert res["u_rms"].tolist() == pytest.approx([230.0] * 3, rel=1e-6)
    assert res["i_rms"].tolist() == pytest.approx([5.0] * 3, rel=1e-6)
    assert res["p_mean"].tolist() == pytest.approx([920.0] * 3, rel=1e-6)  # U x I x cos(phi)


def test_calibration_is_applied_before_the_calculation(spark, tmp_path):
    flac = write_flac(tmp_path / "vi-1363392000_1.flac", sine_raw(W))
    base = run_spark(spark, flac).iloc[0]
    cal2 = {"volts_per_adc_step": 2 * CAL["volts_per_adc_step"], "amps_per_adc_step": 3 * CAL["amps_per_adc_step"]}
    doubled = to_pandas(compute_features_spark(spark, flac, cal2), time_cols=()).iloc[0]
    assert doubled["u_rms"] == pytest.approx(2 * base["u_rms"])
    assert doubled["i_rms"] == pytest.approx(3 * base["i_rms"])
    assert doubled["p_mean"] == pytest.approx(6 * base["p_mean"])


@pytest.mark.parametrize("preaggregate", MODES)
def test_two_files_are_processed_independently(spark, tmp_path, preaggregate):
    f1 = write_flac(tmp_path / "vi-1363392000_1.flac", raw24(2 * W + 500, seed=1))
    f2 = write_flac(tmp_path / "vi-1363395600_2.flac", raw24(3 * W, seed=2))
    res = run_spark(spark, [f1, f2], block_windows=1, preaggregate=preaggregate)
    assert set(res["file"]) == {f1.name, f2.name}
    for f in (f1, f2):  # chaque fichier = sa propre numérotation de fenêtres, comme la référence
        ref, _ = run_python(f)
        compare_results(res[res["file"] == f.name].drop(columns="file"), ref, ["window_index"])
    assert res[res["file"] == f2.name]["window_start_utc"].iloc[0] == "2013-03-16 01:00:00"


def test_wrong_sample_rate_or_channel_count_is_rejected(spark, tmp_path):
    with pytest.raises(ValueError):
        build_blocks([write_flac(tmp_path / "slow.flac", sine_raw(W), samplerate=8_000)])
    mono = tmp_path / "mono.flac"
    sf.write(str(mono), sine_raw(W)[:, 0], 16_000, subtype="PCM_24", format="FLAC")
    with pytest.raises(ValueError):
        build_blocks([mono])


def test_blocks_are_aligned_on_window_boundaries(tmp_path):
    flac = write_flac(tmp_path / "vi-1363392000_1.flac", raw24(5 * W + 7))
    tasks, files = build_blocks([flac], block_windows=2)
    assert all(s % W == 0 for s in tasks["start"]) and tasks["frames"].sum() == 5 * W + 7
    assert list(files["start_unix"]) == [1363392000]


def test_quality_report_matches_the_reference(spark, tmp_path):
    flac = write_flac(tmp_path / "vi-1363392000_236972.flac", sine_raw(3 * W + 1_280))
    _, ref = run_python(flac)
    feats = compute_features_spark(spark, flac, CAL)
    rep = quality_report(feats, CAL, W, 60 * W, None)
    for k in ("total_samples", "windows", "incomplete_windows", "last_window_samples",
              "mapping_plausible", "phase_difference_applied", "channel_mapping"):
        assert rep[k] == ref[k], k
    assert rep["global_u_rms_v"] == pytest.approx(ref["global_u_rms_v"], rel=1e-12)
    assert rep["global_i_rms_a"] == pytest.approx(ref["global_i_rms_a"], rel=1e-12)


def test_implausible_voltage_is_flagged_in_the_report(spark, tmp_path):
    flac = write_flac(tmp_path / "vi-1_1.flac", sine_raw(W)[:, ::-1].copy())  # canaux inversés
    rep = quality_report(compute_features_spark(spark, flac, CAL), CAL, W, 60 * W, None)
    assert rep["mapping_plausible"] is False


def test_end_to_end_a_then_b_matches_python(spark, tmp_path):
    flac = write_flac(tmp_path / "vi-1363392000_236972.flac", raw24(40 * W + 3_000, seed=6))
    ref_a, _ = run_python(flac)
    ref = ukdale_datamining(ref_a, history_minutes=0.1)
    res = to_pandas(ukdale_datamining_spark(compute_features_spark(spark, flac, CAL, block_windows=7),
                                            0.1, ("file",)), time_cols=()).drop(columns="file")
    compare_results(res, ref, ["window_index"])


def test_original_flac_is_never_modified(spark, tmp_path):
    flac = write_flac(tmp_path / "vi-1_1.flac", sine_raw(W))
    before = hashlib.sha256(flac.read_bytes()).hexdigest()
    run_spark(spark, flac)
    assert hashlib.sha256(flac.read_bytes()).hexdigest() == before
