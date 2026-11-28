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
    "run_id", "campaign", "dataset", "method", "size_s", "p", "P", "block_windows", "rep", "order",
    "status", "equivalence", "duration_s", "submit_duration_s", "peak_rss_mb", "jobs", "stages", "tasks_total",
    "tasks_failed", "windows", "started_at", "error",
]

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
    # metropt3 : référence locale équitable (P1)
    "metropt3": dict(dataset="metropt3", sizes=[FULL], ps=[1, 2, 4], Ps=[16], ws=[0], reps=5),
}


# ----------------------------------------------------------------------------------------------------- plan
def build_plan(campaign: str, sizes=None, ps=None, Ps=None, ws=None, reps=None, seed: int = 20260301) -> list[dict]:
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
            # B0 : une exécution par (taille, répétition) ; fil unique
            batch.append(dict(dataset=ds, method="B0", size_s=size, p=1, P=0, block_windows=0, rep=rep))
            for p, P, w in itertools.product(cfg["ps"], cfg["Ps"], cfg["ws"]):
                batch.append(dict(dataset=ds, method="spark", size_s=size, p=p, P=P, block_windows=w, rep=rep))
        rng.shuffle(batch)
        plan.extend(batch)
    for i, r in enumerate(plan, 1):
        r["campaign"] = campaign
        r["order"] = i
        r["run_id"] = make_run_id(r)
    return plan


def make_run_id(r: dict) -> str:
    return (f"{r['campaign']}-{r['dataset']}-{r['method']}-s{r['size_s']}-p{r['p']}-P{r['P']}"
            f"-w{r['block_windows']}-r{r['rep']}")


# ----------------------------------------------------------------------------------------------------- exécution
def _worker_cmd(r: dict, outdir: Path) -> list[str]:
    py = sys.executable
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
    name = "ukdale_features.csv" if r["dataset"] == "ukdale" else "metropt3_features.csv"
    return outdir / name


def run_one(r: dict, timeout_s: int, runs_dir: Path) -> dict:
    outdir = runs_dir / r["run_id"]
    outdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1")
    if r["method"] == "B0":
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    row = {c: "" for c in COLUMNS}
    row.update({k: r[k] for k in ("run_id", "campaign", "dataset", "method", "size_s", "p", "P", "block_windows",
                                  "rep", "order")})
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
    stem = "ukdale" if r["dataset"] == "ukdale" else "metropt3"
    if r["method"] == "B0":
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
            ref_by_key.setdefault((row["dataset"], row["size_s"]), runs_dir / row["run_id"])
    for row in rows:
        if row["status"] != "ok":
            row["equivalence"] = "sans_objet"
            continue
        if row["method"] == "B0":
            row["equivalence"] = "reference"
            continue
        ref = ref_by_key.get((row["dataset"], row["size_s"]))
        if ref is None:
            row["equivalence"] = "non_verifie"
            continue
        name = "ukdale_features.csv" if row["dataset"] == "ukdale" else "metropt3_features.csv"
        key = "window_index" if row["dataset"] == "ukdale" else "window_start"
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
    pd.DataFrame(allrows)[COLUMNS].to_csv(runs_csv, index=False)
    bad = [x for x in allrows if x["status"] != "ok" or x["equivalence"] == "ECART"]
    print(f"Terminé. {len(allrows)} lignes dans {runs_csv} ; {len(bad)} échec(s) ou écart(s).")


if __name__ == "__main__":
    main()
