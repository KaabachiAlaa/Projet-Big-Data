import numpy as np
import pandas as pd

from src.metropt3_anomaly_example import alert_runs, evaluate, run


def test_alert_runs_requires_consecutive_windows():
    f = np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1], dtype=bool)
    assert alert_runs(f, 7) == []
    assert alert_runs(f, 3) == [(0, 2), (4, 9)]


def _synthetic():
    t = pd.date_range("2020-02-01", "2020-06-10", freq="5min")
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"window_start": t.strftime("%Y-%m-%d %H:%M:%S"), "is_missing_window": False})
    for s in ("TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"):
        d[f"{s}_mean"] = rng.normal(0, 1, len(t))
        d[f"{s}_std_pop"] = rng.normal(1, 0.1, len(t))
        d[f"{s}_mean_vs_hist"] = rng.normal(0, 0.2, len(t))
    inc = (t >= "2020-05-30 00:00") & (t <= "2020-05-30 06:00")
    for c in ("TP3_mean", "H1_mean", "Motor_current_mean", "DV_pressure_mean", "Reservoirs_mean"):
        d.loc[inc, c] += 8.0                                              # incident injecté : plusieurs signaux déviants
    return d


def test_injected_incident_is_detected_and_false_alerts_are_counted():
    res = run(_synthetic())
    assert res["train_windows"] > 0 and res["validation_windows"] > 0
    inc = [i for i in res["incidents"] if i["start"].startswith("2020-05-29")][0]
    assert inc["evaluable"] and inc["detected"] and inc["delay_min"] is not None
    assert res["false_alerts_per_day"] >= 0


def test_unevaluable_incident_when_windows_missing():
    d = _synthetic()
    d.loc[(pd.to_datetime(d.window_start) >= "2020-05-29 23:30") & (pd.to_datetime(d.window_start) <= "2020-05-30 06:00"),
          "is_missing_window"] = True
    res = run(d)
    inc = [i for i in res["incidents"] if i["start"].startswith("2020-05-29")][0]
    assert inc["evaluable"] is False and inc["detected"] is None
