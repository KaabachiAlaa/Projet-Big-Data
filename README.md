# Projet Big Data M2 DSIR — Groupe 8 : Python local ou PySpark ?

REZGUI Mayssem Jihene, KAABACHI Alaa, KHASKHOUSSI Salim — responsable : Dr. Chiraz Trabelsi.

Traitements A (agrégations par fenêtres) et B (variables temporelles) sur **MetroPT-3** (fenêtres de 5 min) et
**UK-DALE** 16 kHz (fenêtres d'1 s), en Python (référence) et en PySpark ; équivalence vérifiée (J3), benchmarks
Q1/Q2 (J4), règle de choix de configuration Q3 (J5), limites (J6). Rapport : `rapport/rapport.pdf`.

Toutes les mesures sont faites sur **une seule machine** (Spark `local[p]`) : aucune conclusion sur un cluster.

## Contenu du dépôt

| Dossier / fichier | Contenu |
|---|---|
| `src/` | référence Python, version PySpark, banc de mesure, sélecteur, scripts des figures |
| `tests/` | tests numériques et temporels (pytest) |
| `configs/experiments.json` | paramètres figés : campagnes, grille p × P, délais, marge, tolérance, graine |
| `manifests/` | manifestes des données (`ukdale_files.csv` : 141 fichiers, tailles, SHA-256) |
| `results/benchmarks_ami/runs.csv` | **toutes les exécutions de J4/J5** (une ligne par exécution, échecs compris) |
| `results/benchmarks_ami/` | résumés, sorties du sélecteur, précision du modèle de durée, figures |
| `results/benchmarks/` | essais préliminaires (pilote, effet de Q, p jusqu'à 16) sur le poste de J3 |
| `results/spark/equivalence_report.json` | contrôle d'équivalence Python/Spark (J3) |
| `results/diag/` | diagnostic des temps de tâches (P = 16 et 256) |
| `results/logs/` | journaux bruts des campagnes |
| `environment/` | versions et description des machines |
| `docs/essais_echoues.md` | essais échoués, anomalies et corrections |
| `contributions.md` | répartition du travail et déclaration des outils d'assistance |

## Installation

Python 3.13/3.14, Java 17 ou 21.

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows (Linux/macOS : source .venv/bin/activate)
pip install -r requirements.txt -r requirements_j4.txt
```

Versions exactes validées : `environment/requirements_frozen.txt`.

## Données (non jointes au dépôt)

- **MetroPT-3** : UCI, jeu 791, DOI 10.24432/C5VW3R, CC BY 4.0. Placer `MetroPT3(AirCompressor).csv` dans
  `data/metropt3/` (SHA-256 `db30ccb4…793e24`).
- **UK-DALE** : UKERC/CEDA, DOI 10.5286/UKERC.EDC.000002, CC BY 4.0. `calibration_house_1.cfg` est fourni dans
  `data/ukdale/`. Fichier de J3 : `house_1/2013/wk11/vi-1363392000_236972.flac`. Fichiers de J4 : les 141 fichiers
  horaires de `house_1/2013/wk12` listés dans `manifests/ukdale_files.csv` (vérifier avec
  `results/manifest_ukdale_wk12.sha256`).

Respecter les conditions de diffusion des données ; ne pas tenter de réidentifier les occupants.

## Petit test de reproduction (sans les 28 Go)

```bash
python -m pytest -k "not real_data"                  # tests sur données synthétiques, quelques minutes
```

Avec le seul fichier de J3 et MetroPT-3 :

```bash
python -m src.metropt3_spark --input "data/metropt3/MetroPT3(AirCompressor).csv"
python -m src.ukdale_spark --input data/ukdale/vi-1363392000_236972.flac --calibration data/ukdale/calibration_house_1.cfg
python -m src.compare_python_spark
python -m pytest tests
```

## Reproduction complète (J4/J5, 141 fichiers)

Les campagnes reprennent là où elles se sont arrêtées : une exécution réussie n'est jamais refaite.

```bash
python -m src.benchmark --campaign q1_files --outdir results/benchmarks_ami
python -m src.benchmark --campaign q1_files --sizes 20 24 28 --reps 5 --outdir results/benchmarks_ami
python -m src.benchmark --campaign q2_files --outdir results/benchmarks_ami
python -m src.benchmark --campaign q3_cal   --outdir results/benchmarks_ami
python -m src.benchmark --campaign q3_test --reps 5 --outdir results/benchmarks_ami
python -m src.benchmark --campaign q3_big   --outdir results/benchmarks_ami
python -m src.selector --dir results/benchmarks_ami
python -m src.selector --dir results/benchmarks_ami --test-campaign q3_big --deadlines 60 90 120 180 240 --tag _big
python -m src.model_accuracy --dir results/benchmarks_ami
python -m src.benchmark_figures --dir results/benchmarks_ami
python -m src.metropt3_anomaly_example
```

### Variante avec AQE activé (B2, B3, B4 sous la même politique AQE)

```bash
python -m src.benchmark --campaign q3_cal_aqe  --outdir results/benchmarks_ami
python -m src.benchmark --campaign q3_test_aqe --reps 3 --outdir results/benchmarks_ami
python -m src.selector --dir results/benchmarks_ami --cal-campaign q3_cal_aqe --test-campaign q3_test_aqe \
    --spark-method spark_aqe --b0-campaign q3_test --tag _aqe
```

### Périmètre « depuis les données préparées » (Parquet)

```bash
python -m src.ukdale_spark --input $(ls data/ukdale/vi-*.flac | head -32) --calibration data/ukdale/calibration_house_1.cfg \
    --master local[4] --keep-file --no-datamining --outdir results/prepared/prep_32f --parquet-out results/prepared/ukdale_A_32f
python -m src.prepared_bench --parquet results/prepared/ukdale_A_32f --engine python --rep 1
python -m src.prepared_bench --parquet results/prepared/ukdale_A_32f --engine spark --p 4 --P 16 --rep 1 --check
```

## Règles principales

- Données originales intactes ; résultats uniquement dans `results/`.
- Écart-type de population ; fusion des blocs par la formule de Chan (jamais une moyenne de moyennes).
- Fenêtres vides conservées et identifiables ; historique défini en durée, sans fuite du futur.
- Tolérance d'équivalence figée à J1 : |v − r| ≤ 1e-9 + 1e-9 |r|.
- Spark : fuseau UTC, ANSI désactivé, AQE désactivé sauf campagnes `*_aqe`.

Détails : `audit_rules.md`, `docs/J3_pyspark.md`, `docs/J4_benchmark.md`.
