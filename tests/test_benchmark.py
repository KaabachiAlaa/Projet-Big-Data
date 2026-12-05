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


# ----------------------------------------------------------------------------- campagnes multi-fichiers et sélecteur
def test_file_campaign_sizes_and_methods():
    q1 = build_plan("q1_files")
    assert {r["method"] for r in q1} == {"B0", "B0par", "spark"}
    assert len(q1) == 7 * 3 * 3               # 7 volumes x 3 méthodes x 3 répétitions
    assert len(build_plan("q2_files")) == 3 * (1 + 3 * 3)
    cal, test = build_plan("q3_cal"), build_plan("q3_test")
    assert {r["offset"] for r in cal} == {0} and {r["offset"] for r in test} == {8}
    assert max(r["size_s"] for r in cal) <= 8   # lots de réglage : fichiers 1 à 4 seulement


def test_calibration_and_test_files_are_disjoint(tmp_path, monkeypatch):
    import src.benchmark as b
    (tmp_path / "ukdale").mkdir()
    for i in range(30):
        (tmp_path / "ukdale" / f"vi-{1363392000 + 3600 * i}_{i:06d}.flac").write_bytes(b"x")
    monkeypatch.setattr(b, "DATA_DIR", tmp_path)
    cal = set(b.list_flacs(4, 0))
    test = set(b.list_flacs(16, 8))
    assert len(cal) == 4 and len(test) == 16 and not (cal & test)


def _selector_runs():
    rows = []
    def add(camp, method, size, p, P, t):
        for _ in range(2):
            rows.append(dict(campaign=camp, method=method, size_s=size, p=p, P=P, duration_s=t, status="ok"))
    for p, base, slope in ((1, 8.0, 3.0), (2, 9.0, 1.6), (4, 10.0, 0.9)):
        for P, extra in ((16, 0.0), (64, 1.0)):
            for V in (1, 2, 4):
                add("q3_cal", "spark", V, p, P, base + extra + slope * V)
            for V in (4, 8):
                add("q3_test", "spark", V, p, P, base + extra + slope * V)
    for V in (4, 8):
        add("q3_test", "B0", V, 1, 0, 2.8 * V)
    return pd.DataFrame(rows)


def test_selector_fits_line_and_respects_deadline():
    from src.selector import choose, evaluate, fit_models
    runs = _selector_runs()
    models = fit_models(runs[runs["campaign"] == "q3_cal"])
    a, b = models[(2, 16)]
    assert abs(a - 9.0) < 1e-9 and abs(b - 1.6) < 1e-9
    # délai large : le moins coûteux (p=1) ; délai serré : une configuration plus rapide
    assert choose(models, 4, 100.0, 0.0)[0] == 1
    assert choose(models, 4, 15.0, 0.0)[0] != 1
    res = evaluate(runs, deadlines=[15.0, 100.0], margin=0.1)
    assert set(res["method"]) >= {"B3 ressources seules", "B4 choix conjoint", "B2 p,P fixes (réglés sur calibration)", "B0 Python (1 cœur)"}
    b4 = res[(res["method"] == "B4 choix conjoint") & (res["deadline_s"] == 100.0)]
    assert b4["met"].all() and (b4["p"] == 1).all()


def test_selector_never_trains_on_test_lots():
    from src.selector import evaluate
    runs = _selector_runs()
    # fausser les durées de test ne doit pas changer le choix (le réglage n'utilise que q3_cal)
    runs2 = runs.copy()
    runs2.loc[runs2["campaign"] == "q3_test", "duration_s"] *= 5
    a = evaluate(runs, deadlines=[30.0], margin=0.1)
    b = evaluate(runs2, deadlines=[30.0], margin=0.1)
    assert a[["method", "volume_files", "p", "P"]].equals(b[["method", "volume_files", "p", "P"]])


def test_q3_big_is_disjoint_from_calibration_and_test():
    big, test, cal = build_plan("q3_big"), build_plan("q3_test"), build_plan("q3_cal")
    assert {r["size_s"] for r in big} == {32} and {r["offset"] for r in big} == {24}
    assert 24 >= 8 + max(r["size_s"] for r in test)          # q3_test = fichiers 9 à 24 ; q3_big commence au 25
    assert 24 >= max(r["size_s"] for r in cal)
    assert len(big) == 3 * (1 + 9)


def test_reps_extension_keeps_first_run_ids():
    a = {r["run_id"] for r in build_plan("q3_test", reps=3)}
    b = {r["run_id"] for r in build_plan("q3_test", reps=5)}
    assert a < b and len(b) == len(a) * 5 // 3                 # passer de 3 à 5 répétitions n'ajoute que r4 et r5


def test_selector_test_campaign_switch():
    from src.selector import evaluate
    runs = _selector_runs()
    big = runs[runs["campaign"] == "q3_test"].copy()
    big["campaign"] = "q3_big"
    res = evaluate(pd.concat([runs[runs["campaign"] == "q3_cal"], big]), [30.0], 0.1, test_campaign="q3_big")
    assert len(res) > 0
