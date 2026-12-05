"""Banc de mesure J4 : Python local (B0) contre PySpark (B1) sur le traitement A.

Chaque exécution est un PROCESSUS distinct (pas de cache de session entre essais) lancé avec une limite de temps.
Le banc ne décide rien : il construit un plan d'essais, les exécute dans un ordre mélangé (graine fixée), et
enregistre une ligne par exécution dans results/benchmarks/runs.csv, y compris les échecs. Il est reprenable :
une exécution déjà réussie (même identifiant) n'est pas refaite.

Deux durées sont enregistrées, car le guide demande de les publier séparément :
  duration_s         traitement seul, mesuré dans le processus (après création de la session Spark)
  submit_duration_s  de la soumission à la sortie disponible (inclut démarrage de Python et de la JVM)

Facteurs : taille du lot (secondes de signal UK-DALE), p (cœurs locaux, master local[p]), P (partitions de shuffle),
W (fenêtres décodées par tâche, donc nombre de tâches de lecture Q), répétitions. B0 est lancé avec 1 fil de calcul
(variables OMP/MKL/OPENBLAS fixées à 1).

Usage :
    python -m src.benchmark --campaign pilot --dry-run
    python -m src.benchmark --campaign pilot
    python -m src.benchmark --campaign ukdale_grid --reps 3
    python -m src.benchmark --campaign q_effect
    python -m src.benchmark --campaign p_wide
    python -m src.benchmark --campaign metropt3 --reps 5
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import subprocess
import sys
import threading
import time
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from .common import DATA_DIR, RESULTS_DIR, ROOT

BENCH_DIR = RESULTS_DIR / "benchmarks"
UK_FLAC = DATA_DIR / "ukdale" / "vi-1363392000_236972.flac"
UK_CAL = DATA_DIR / "ukdale" / "calibration_house_1.cfg"
METRO_CSV = DATA_DIR / "metropt3" / "MetroPT3(AirCompressor).csv"
FULL = 0  # size_s == 0 : fichier entier

warnings.filterwarnings("ignore", category=FutureWarning)

COLUMNS = [
    "run_id", "campaign", "dataset", "method", "size_s", "offset", "p", "P", "block_windows", "rep", "order",
    "status", "equivalence", "duration_s", "submit_duration_s", "peak_rss_mb", "jobs", "stages", "tasks_total",
    "tasks_failed", "windows", "input_mb", "shuffle_read_mb", "shuffle_write_mb", "spill_mb", "executor_run_s",
    "task_med_ms", "task_max_ms", "started_at", "error",
]

# Dans les campagnes « ukdale_files », size_s est un NOMBRE DE FICHIERS FLAC (d'une heure chacun) et non des secondes.
ALL_FILES = 0

# Plans par campagne : valeurs par défaut, modifiables en ligne de commande.
DEFAULTS = {
    # pilot : 3 configurations, tailles réduites, 3 répétitions (guide : pilote avant la grille)
    "pilot": dict(dataset="ukdale", sizes=[900], ps=[1, 4], Ps=[16], ws=[60], reps=3),
    # ukdale_grid : volume x p x P, une seule stratégie de lecture (W fixé), AQE désactivé
    "ukdale_grid": dict(dataset="ukdale", sizes=[900, 1800, FULL], ps=[1, 2, 4], Ps=[16, 64, 256], ws=[60], reps=3),
    # q_effect : à volume et p fixés, effet du nombre de tâches de lecture (guide P2) ; P fixé
    "q_effect": dict(dataset="ukdale", sizes=[FULL], ps=[4], Ps=[16], ws=[10, 30, 60, 300, 900, 3600], reps=3),
    # p_wide : au-delà de 4 cœurs, sur le fichier entier (p = 16 correspond à local[*] sur une machine à 16 cœurs logiques)
    "p_wide": dict(dataset="ukdale", sizes=[FULL], ps=[1, 2, 4, 8, 16], Ps=[16], ws=[60], reps=3),
    # q1_files : volume (nombre de fichiers) : B0 mono-processus, B0 sur p processus, Spark local[p] (Q1)
    "q1_files": dict(dataset="ukdale_files", sizes=[1, 2, 4, 8, 16, 32, ALL_FILES], ps=[4], Ps=[16], ws=[60], reps=3,
                     methods=["B0", "B0par", "spark"]),
    # q2_files : à volume fixé (16 fichiers), p x P, avec octets échangés (Q2)
    "q2_files": dict(dataset="ukdale_files", sizes=[16], ps=[1, 2, 4], Ps=[16, 64, 256], ws=[60], reps=3,
                     methods=["B0", "spark"]),
    # q3_cal : lots de RÉGLAGE de la règle (fichiers 1 à 4) ; q3_test : lots de TEST (fichiers 9 et suivants), jamais
    # vus par le réglage. spark_aqe = B2 : configuration fixe p=4, P=64, AQE activé.
    "q3_cal": dict(dataset="ukdale_files", sizes=[1, 2, 4], offset=0, ps=[1, 2, 4], Ps=[16, 64, 256], ws=[60], reps=3,
                   methods=["spark"]),
    "q3_test": dict(dataset="ukdale_files", sizes=[4, 8, 16], offset=8, ps=[1, 2, 4], Ps=[16, 64, 256], ws=[60], reps=2,
                    methods=["B0", "spark", "spark_aqe"]),
    # q3_big : lots de TEST de plus grand volume (fichiers 25 à 56), au-delà de tous les volumes de calibration et de
    # q3_test (guide : « tester séparément un volume intermédiaire et un volume plus grand »). Jamais vus par le réglage.
    "q3_big": dict(dataset="ukdale_files", sizes=[32], offset=24, ps=[1, 2, 4], Ps=[16, 64, 256], ws=[60], reps=3,
                   methods=["B0", "spark"]),
    # Variante opérationnelle avec AQE ACTIVÉ (guide P4/P5 : B2, B3, B4 comparées avec la même politique AQE, et la
    # comparaison opérationnelle doit inclure AQE activé). Même grille p x P, mêmes lots que q3_cal / q3_test / q3_big ;
    # la règle est réajustée sur q3_cal_aqe et testée sur q3_test_aqe et q3_big_aqe.
    "q3_cal_aqe": dict(dataset="ukdale_files", sizes=[1, 2, 4], offset=0, ps=[1, 2, 4], Ps=[16, 64, 256], ws=[60],
                       reps=3, methods=["spark_aqe_grid"]),
    "q3_test_aqe": dict(dataset="ukdale_files", sizes=[4, 8, 16], offset=8, ps=[1, 2, 4], Ps=[16, 64, 256], ws=[60],
                        reps=5, methods=["spark_aqe_grid"]),
    "q3_big_aqe": dict(dataset="ukdale_files", sizes=[32], offset=24, ps=[1, 2, 4], Ps=[16, 64, 256], ws=[60], reps=3,
                       methods=["spark_aqe_grid"]),
    # metropt3 : référence locale équitable (P1)
    "metropt3": dict(dataset="metropt3", sizes=[FULL], ps=[1, 2, 4], Ps=[16], ws=[0], reps=5),
}


# ----------------------------------------------------------------------------------------------------- plan
def build_plan(campaign: str, sizes=None, ps=None, Ps=None, ws=None, reps=None, seed: int = 20260301) -> list[dict]:  # noqa: E501
    """Liste ordonnée d'exécutions. L'ordre est mélangé À L'INTÉRIEUR de chaque répétition (graine fixée), pour ne
    pas associer une configuration à un moment de la journée (chaleur, cache, tâches de fond)."""
    cfg = dict(DEFAULTS[campaign])
    for k, v in (("sizes", sizes), ("ps", ps), ("Ps", Ps), ("ws", ws), ("reps", reps)):
        if v is not None:
            cfg[k] = v
    ds = cfg["dataset"]
    rng = random.Random(seed)
    plan: list[dict] = []
    for rep in range(1, cfg["reps"] + 1):
        batch = []
        for size in cfg["sizes"]:
            methods = cfg.get("methods", ["B0", "spark"])
            off = cfg.get("offset", 0)
            if "B0" in methods:  # une exécution par (taille, répétition) ; fil unique
                batch.append(dict(dataset=ds, method="B0", size_s=size, offset=off, p=1, P=0, block_windows=0, rep=rep))
            if "B0par" in methods:  # B0 sur p processus, un fichier par tâche
                for p in cfg["ps"]:
                    batch.append(dict(dataset=ds, method="B0par", size_s=size, offset=off, p=p, P=0, block_windows=0, rep=rep))
            if "spark" in methods:
                for p, P, w in itertools.product(cfg["ps"], cfg["Ps"], cfg["ws"]):
                    batch.append(dict(dataset=ds, method="spark", size_s=size, offset=off, p=p, P=P,
                                      block_windows=w, rep=rep))
            if "spark_aqe_grid" in methods:  # toute la grille p x P avec AQE activé
                for p, P, w in itertools.product(cfg["ps"], cfg["Ps"], cfg["ws"]):
                    batch.append(dict(dataset=ds, method="spark_aqe", size_s=size, offset=off, p=p, P=P,
                                      block_windows=w, rep=rep))
            if "spark_aqe" in methods:  # B2 : configuration fixe choisie avant le test
                batch.append(dict(dataset=ds, method="spark_aqe", size_s=size, offset=off, p=4, P=64,
                                  block_windows=cfg["ws"][0], rep=rep))
        rng.shuffle(batch)
        plan.extend(batch)
    for i, r in enumerate(plan, 1):
        r["campaign"] = campaign
        r["order"] = i
        r["run_id"] = make_run_id(r)
    return plan


def make_run_id(r: dict) -> str:
    off = f"-o{r['offset']}" if r.get("offset") else ""
    return (f"{r['campaign']}-{r['dataset']}-{r['method']}-s{r['size_s']}{off}-p{r['p']}-P{r['P']}"
            f"-w{r['block_windows']}-r{r['rep']}")


# ----------------------------------------------------------------------------------------------------- exécution
def list_flacs(n: int, offset: int = 0) -> list[str]:
    """n fichiers FLAC à partir du rang `offset`, par ordre alphabétique (= chronologique) ; n = 0 : tous."""
    files = sorted(str(p) for p in (DATA_DIR / "ukdale").glob("vi-*.flac"))[offset:]
    return files if n == ALL_FILES else files[:n]


def _worker_cmd(r: dict, outdir: Path) -> list[str]:
    py = sys.executable
    if r["dataset"] == "ukdale_files":
        files = list_flacs(r["size_s"], r.get("offset", 0))
        if r["method"] in ("B0", "B0par"):
            return [py, "-m", "src.bench_worker", "--dataset", "ukdale_files", "--outdir", str(outdir),
                    "--calibration", str(UK_CAL), "--workers", str(r["p"] if r["method"] == "B0par" else 1),
                    "--input", *files]
        return [py, "-m", "src.ukdale_spark", "--input", *files, "--calibration", str(UK_CAL),
                "--outdir", str(outdir), "--master", f"local[{r['p']}]", "--shuffle-partitions", str(r["P"]),
                "--block-windows", str(r["block_windows"]), "--no-datamining", "--keep-file",
                *(["--aqe"] if r["method"] == "spark_aqe" else [])]
    if r["method"] == "B0":
        cmd = [py, "-m", "src.bench_worker", "--dataset", r["dataset"], "--outdir", str(outdir)]
        if r["dataset"] == "ukdale":
            cmd += ["--input", str(UK_FLAC), "--calibration", str(UK_CAL)]
            if r["size_s"]:
                cmd += ["--max-seconds", str(r["size_s"])]
        else:
            cmd += ["--input", str(METRO_CSV)]
        return cmd
    common = ["--outdir", str(outdir), "--master", f"local[{r['p']}]", "--shuffle-partitions", str(r["P"]),
              "--no-datamining"]
    if r["dataset"] == "ukdale":
        cmd = [py, "-m", "src.ukdale_spark", "--input", str(UK_FLAC), "--calibration", str(UK_CAL), *common,
               "--block-windows", str(r["block_windows"])]
        if r["size_s"]:
            cmd += ["--max-seconds", str(r["size_s"])]
        return cmd
    return [py, "-m", "src.metropt3_spark", "--input", str(METRO_CSV), *common]


class _RssSampler(threading.Thread):
    """Mémoire résidente maximale de l'arbre de processus (psutil, facultatif)."""

    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.pid, self.peak, self._stop = pid, 0.0, threading.Event()

    def run(self):
        try:
            import psutil
        except ImportError:
            return
        while not self._stop.is_set():
            try:
                root = psutil.Process(self.pid)
                total = sum(p.memory_info().rss for p in [root, *root.children(recursive=True)])
                self.peak = max(self.peak, total / 2**20)
            except Exception:
                pass
            self._stop.wait(0.25)

    def stop(self) -> float:
        self._stop.set()
        self.join(timeout=2)
        return self.peak


def _output_csv(r: dict, outdir: Path) -> Path:
    name = "metropt3_features.csv" if r["dataset"] == "metropt3" else "ukdale_features.csv"
    return outdir / name


def run_one(r: dict, timeout_s: int, runs_dir: Path) -> dict:
    outdir = runs_dir / r["run_id"]
    outdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1")
    if r["method"] in ("B0", "B0par"):
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    row = {c: "" for c in COLUMNS}
    row.update({k: r[k] for k in ("run_id", "campaign", "dataset", "method", "size_s", "p", "P", "block_windows",
                                  "rep", "order")})
    row["offset"] = r.get("offset", 0)
    row["started_at"] = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(_worker_cmd(r, outdir), cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        sampler = _RssSampler(proc.pid)
        sampler.start()
        try:
            out, _ = proc.communicate(timeout=timeout_s)
            status = "ok" if proc.returncode == 0 else "error"
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
            status = "timeout"
        row["peak_rss_mb"] = round(sampler.stop(), 1)
    except Exception as exc:  # échec de lancement
        row.update(status="error", error=f"{type(exc).__name__}: {exc}",
                   submit_duration_s=round(time.perf_counter() - t0, 3))
        return row
    row["submit_duration_s"] = round(time.perf_counter() - t0, 3)
    row["status"] = status
    (outdir / "log.txt").write_text(out or "", encoding="utf-8")
    if status != "ok":
        row["error"] = " | ".join((out or "").strip().splitlines()[-3:])[:500]
        return row
    _collect(r, row, outdir)
    return row


def _collect(r: dict, row: dict, outdir: Path) -> None:
    """Relit les journaux écrits par le processus (durée interne, jobs, étapes, tâches) et le nombre de fenêtres."""
    stem = "metropt3" if r["dataset"] == "metropt3" else "ukdale"
    if r["method"] in ("B0", "B0par"):
        info = json.loads((outdir / "bench_b0.json").read_text(encoding="utf-8"))
        row["duration_s"] = info["duration_s"]
    else:
        run = json.loads((outdir / f"{stem}_spark_run.json").read_text(encoding="utf-8"))
        row["duration_s"] = run["timings_local"]["traitement_A_s"]
        dpath = outdir / f"{stem}_spark_diagnostics.json"
        if dpath.exists():
            d = json.loads(dpath.read_text(encoding="utf-8"))
            row.update(jobs=d["jobs"], stages=d["stages"], tasks_total=d["tasks_total"],
                       tasks_failed=d["tasks_failed"])
            io = d.get("io_metrics") or {}
            if io:
                mb = 2**20
                row.update(input_mb=round(io["input_bytes"] / mb, 2), shuffle_read_mb=round(io["shuffle_read_bytes"] / mb, 2),
                           shuffle_write_mb=round(io["shuffle_write_bytes"] / mb, 2),
                           spill_mb=round((io["spill_memory_bytes"] + io["spill_disk_bytes"]) / mb, 2),
                           executor_run_s=io["executor_run_s"])
            tt = (d.get("task_times") or {}).get("heaviest_stage")
            if tt:
                row.update(task_med_ms=tt["quantiles_ms"][2], task_max_ms=tt["quantiles_ms"][4])
    csv = _output_csv(r, outdir)
    if csv.exists():
        row["windows"] = sum(1 for _ in open(csv, encoding="utf-8")) - 1


def check_equivalence(rows: list[dict], runs_dir: Path) -> None:
    """Compare la sortie de chaque exécution Spark à celle de B0 pour le même (jeu, taille), avec la tolérance J1.
    Sans B0 réussi pour cette taille, la vérification n'est pas faite (« non_verifie »)."""
    from .compare_python_spark import compare_files

    ref_by_key: dict = {}
    for row in rows:
        if row["method"] == "B0" and row["status"] == "ok":
            ref_by_key.setdefault((row["dataset"], row["size_s"], row.get("offset", 0)), runs_dir / row["run_id"])
    for row in rows:
        if row["status"] != "ok":
            row["equivalence"] = "sans_objet"
            continue
        if row["method"] == "B0":
            row["equivalence"] = "reference"
            continue
        ref = ref_by_key.get((row["dataset"], row["size_s"], row.get("offset", 0)))
        if ref is None:
            row["equivalence"] = "non_verifie"
            continue
        name = "metropt3_features.csv" if row["dataset"] == "metropt3" else "ukdale_features.csv"
        key = {"ukdale": "window_index", "ukdale_files": ["file", "window_index"]}.get(row["dataset"], "window_start")
        res = compare_files(ref / name, runs_dir / row["run_id"] / name, key)
        row["equivalence"] = "ok" if res["equivalent"] else "ECART"


def load_runs(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", required=True, choices=sorted(DEFAULTS))
    ap.add_argument("--sizes", type=int, nargs="+", help="secondes de signal UK-DALE ; 0 = fichier entier")
    ap.add_argument("--ps", type=int, nargs="+", help="cœurs locaux p")
    ap.add_argument("--Ps", type=int, nargs="+", help="partitions de shuffle P")
    ap.add_argument("--ws", type=int, nargs="+", help="fenêtres (secondes) décodées par tâche")
    ap.add_argument("--reps", type=int)
    ap.add_argument("--seed", type=int, default=20260301)
    ap.add_argument("--timeout", type=int, default=900, help="limite par exécution, en secondes")
    ap.add_argument("--outdir", default=str(BENCH_DIR))
    ap.add_argument("--dry-run", action="store_true", help="afficher le plan sans rien exécuter")
    args = ap.parse_args()

    plan = build_plan(args.campaign, args.sizes, args.ps, args.Ps, args.ws, args.reps, args.seed)
    out = Path(args.outdir)
    runs_dir, runs_csv = out / "runs", out / "runs.csv"
    done = set(load_runs(runs_csv).query("status == 'ok'")["run_id"]) if runs_csv.exists() else set()
    todo = [r for r in plan if r["run_id"] not in done]
    print(f"{len(plan)} exécutions prévues, {len(plan) - len(todo)} déjà réussies, {len(todo)} à faire.")
    if args.dry_run:
        for r in plan:
            print(f"  {r['order']:>3} {r['run_id']}")
        return
    out.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    new_rows: list[dict] = []
    for i, r in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {r['run_id']} ...", end=" ", flush=True)
        row = run_one(r, args.timeout, runs_dir)
        print(f"{row['status']}  {row['duration_s']} s (soumission {row['submit_duration_s']} s)")
        new_rows.append(row)
        # écriture immédiate : une interruption ne perd aucune mesure
        old = load_runs(runs_csv)
        old = old[~old["run_id"].isin([row["run_id"]])]
        pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(runs_csv, index=False)
    # équivalence sur l'ensemble des lignes du fichier
    allrows = load_runs(runs_csv).to_dict("records")
    check_equivalence(allrows, runs_dir)
    pd.DataFrame(allrows).reindex(columns=COLUMNS).to_csv(runs_csv, index=False)
    bad = [x for x in allrows if x["status"] != "ok" or x["equivalence"] == "ECART"]
    print(f"Terminé. {len(allrows)} lignes dans {runs_csv} ; {len(bad)} échec(s) ou écart(s).")


if __name__ == "__main__":
    main()
