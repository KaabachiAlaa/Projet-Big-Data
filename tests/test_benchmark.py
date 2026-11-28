"""Banc J4 : plan d'essais, reprise, tableaux (sans lancer Spark)."""
import pandas as pd

from src.benchmark import COLUMNS, build_plan, check_equivalence, make_run_id
from src.benchmark_figures import speedup_table, summarize


def test_grid_size_matches_guide_budget():
    plan = build_plan("ukdale_grid")
    spark = [r for r in plan if r["method"] == "spark"]
    b0 = [r for r in plan if r["method"] == "B0"]
    assert len(spark) == 3 * 3 * 3 * 3      # volumes x p x P x répétitions = 81 (guide P3)
    assert len(b0) == 3 * 3                 # une exécution B0 par (volume, répétition)


def test_plan_is_reproducible_and_ids_unique():
    a, b = build_plan("ukdale_grid", seed=1), build_plan("ukdale_grid", seed=1)
    assert [r["run_id"] for r in a] == [r["run_id"] for r in b]
    assert len({r["run_id"] for r in a}) == len(a)
    assert [r["run_id"] for r in a] != [r["run_id"] for r in build_plan("ukdale_grid", seed=2)]


def test_order_is_shuffled_within_each_repetition_only():
    plan = build_plan("ukdale_grid")
    reps = [r["rep"] for r in plan]
    assert reps == sorted(reps)             # toutes les répétitions 1 avant les 2, etc.
    first = [r["run_id"] for r in plan if r["rep"] == 1]
    assert first != sorted(first)           # mais mélangé à l'intérieur


def test_overrides_and_run_id():
    plan = build_plan("pilot", sizes=[60], ps=[2], Ps=[4], ws=[30], reps=1)
    assert len(plan) == 2
    assert plan[0]["run_id"] == make_run_id(plan[0])


def _rows():
    base = dict(campaign="c", dataset="ukdale", size_s=60, block_windows=30, status="ok", equivalence="ok",
                peak_rss_mb=100.0, tasks_total=10, windows=60, submit_duration_s=10.0)
    rows = []
    for p, t in ((1, 8.0), (2, 5.0), (4, 4.0)):
        for rep, dt in ((1, 0.0), (2, 0.2)):
            rows.append(dict(base, method="spark", p=p, P=16, duration_s=t + dt, run_id=f"s{p}{rep}"))
    rows.append(dict(base, method="spark", p=4, P=16, duration_s=999.0, status="timeout", run_id="bad"))
    return pd.DataFrame(rows)


def test_summary_ignores_failed_runs_and_computes_speedup():
    s = summarize(_rows())
    assert s["n"].tolist() == [2, 2, 2]
    sp = speedup_table(s).set_index("p")
    assert abs(sp.loc[1, "speedup"] - 1.0) < 1e-12
    assert abs(sp.loc[2, "speedup"] - 8.1 / 5.1) < 1e-12
    assert abs(sp.loc[4, "efficiency"] - (8.1 / 4.1) / 4) < 1e-12
    assert abs(sp.loc[2, "cost_core_s"] - 2 * 5.1) < 1e-12


def test_equivalence_flags_missing_reference(tmp_path):
    rows = [dict(run_id="x", method="spark", dataset="ukdale", size_s=60, status="ok", equivalence="")]
    check_equivalence(rows, tmp_path)
    assert rows[0]["equivalence"] == "non_verifie"


def test_columns_cover_plan_fields():
    assert {"run_id", "method", "p", "P", "block_windows", "duration_s", "submit_duration_s", "status"} <= set(COLUMNS)
