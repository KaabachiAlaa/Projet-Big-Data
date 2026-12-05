#!/usr/bin/env bash
# Construit les deux archives de remise : Tests_M2DSIR.zip et Resultats_M2DSIR.zip (depuis la racine du projet).
set -e
OUT=livrables
RES=results/benchmarks_ami
rm -rf "$OUT"; mkdir -p "$OUT/tests_pkg" "$OUT/resultats_pkg"

# ------------------------------------------------------------------ TESTS : code, versions, paramètres, tests, commandes
{ echo "# Environnement de mesure"; date; python --version; java -version 2>&1 | head -3; echo; echo "# pip freeze"; pip freeze; } > "$OUT/tests_pkg/ENVIRONNEMENT.txt"
cp -r src tests "$OUT/tests_pkg/"
for d in configs environment manifests rapport; do [ -d "$d" ] && cp -r "$d" "$OUT/tests_pkg/" || true; done
for f in README.md contributions.md; do [ -f "$f" ] && cp "$f" "$OUT/tests_pkg/" || true; done
for f in pytest.ini requirements.txt requirements_j4.txt audit_rules.md; do [ -f "$f" ] && cp "$f" "$OUT/tests_pkg/"; done
[ -d docs ] && cp -r docs "$OUT/tests_pkg/"
cat > "$OUT/tests_pkg/REPRODUCTION.md" <<'EOF'
# Reproduction (depuis la racine du projet, environnement virtuel actif)

    pip install -r requirements.txt -r requirements_j4.txt
    python -m pytest tests                                   # tests (certains exigent les vrais fichiers)
    python -m pytest -k "not real_data"                      # sans les vrais fichiers

Équivalence Python / Spark (J3) :

    python -m src.metropt3_spark --input "data/metropt3/MetroPT3(AirCompressor).csv"
    python -m src.ukdale_spark --input data/ukdale/vi-1363392000_236972.flac --calibration data/ukdale/calibration_house_1.cfg
    python -m src.compare_python_spark

Mesures (J4, J5), graine 20260301, ordre aléatoire par répétition ; les campagnes déjà faites ne sont pas refaites :

    python -m src.benchmark --campaign q1_files --outdir results/benchmarks_ami
    python -m src.benchmark --campaign q2_files --outdir results/benchmarks_ami
    python -m src.benchmark --campaign q3_cal   --outdir results/benchmarks_ami
    python -m src.benchmark --campaign q3_test --reps 3 --outdir results/benchmarks_ami
    python -m src.benchmark --campaign q1_files --sizes 20 24 28 --reps 5 --outdir results/benchmarks_ami
    python -m src.benchmark --campaign q3_test --reps 5 --outdir results/benchmarks_ami
    python -m src.benchmark --campaign q3_big --outdir results/benchmarks_ami
    python -m src.selector --dir results/benchmarks_ami
    python -m src.selector --dir results/benchmarks_ami --test-campaign q3_big --deadlines 60 90 120 180 240 --tag _big
    python -m src.benchmark_figures --dir results/benchmarks_ami
    python -m src.metropt3_anomaly_example

Diagnostic des temps de tâches (16 fichiers, p=4) :

    python -m src.ukdale_spark --input <16 premiers fichiers> --calibration data/ukdale/calibration_house_1.cfg --outdir results/diag/P16  --master "local[4]" --shuffle-partitions 16  --block-windows 60 --no-datamining
    python -m src.ukdale_spark --input <16 premiers fichiers> --calibration data/ukdale/calibration_house_1.cfg --outdir results/diag/P256 --master "local[4]" --shuffle-partitions 256 --block-windows 60 --no-datamining
    python -m src.task_distribution --run P16=results/diag/P16 --run P256=results/diag/P256 --out results/diag
EOF
cat > "$OUT/tests_pkg/DONNEES.md" <<'EOF'
# Données (non jointes : volumineuses) et attribution

- UK-DALE : J. Kelly, W. Knottenbelt, "The UK-DALE dataset, domestic appliance-level electricity demand and whole-house
  demand from five UK homes", Scientific Data 2:150007, 2015, DOI 10.1038/sdata.2015.7. Données : UKERC Energy Data Centre
  (CEDA), DOI 10.5286/UKERC.EDC.000002, licence CC BY 4.0. Utilisé : maison 1, 2013, semaine wk11 (J3) et wk12 (J4).
  Adresse de base : https://dap.ceda.ac.uk/edc/d1/887733b3-4c04-471f-9404-9f7459c4a1a0/data/version_0/house_1/2013/
- MetroPT-3 : N. Davari, B. Veloso, R. Ribeiro, J. Gama, UCI Machine Learning Repository, jeu 791, DOI 10.24432/C5VW3R.
  Article : B. Veloso et al., Scientific Data 9:764, 2022, DOI 10.1038/s41597-022-01877-3.
- Semaine 12 (J4) : 1 732 fichiers téléchargés le 29/11/2026 ; seuls les 141 fichiers horaires (environ 201 Mo) sont gardés
  (28 354 292 304 octets de FLAC ; 28 354 292 429 avec le fichier de calibration) ; les fichiers d'environ une minute (3 Mo) sont exclus ; empreintes SHA-256 :
  results/manifest_ukdale_wk12.sha256 (dans l'archive Résultats).
EOF
find "$OUT/tests_pkg" -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null || true
(cd "$OUT/tests_pkg" && zip -qr ../Tests_M2DSIR.zip .)

# ------------------------------------------------------------------ RÉSULTATS : mesures brutes, scripts de figures, vérifications, échecs
R="$OUT/resultats_pkg"
cp "$RES/runs.csv" "$R/"
for f in "$RES"/*.csv "$RES"/*.png; do [ -f "$f" ] && cp "$f" "$R/"; done
for f in results/logs/*.log *.log resume_final.txt resume_ami.txt resume_q1_q2.txt; do [ -f "$f" ] && cp "$f" "$R/" || true; done
[ -f results/manifest_ukdale_wk12.sha256 ] && cp results/manifest_ukdale_wk12.sha256 "$R/"
[ -d results/diag ] && cp -r results/diag "$R/diag"
[ -f results/metropt3/metropt3_anomaly_example.json ] && cp results/metropt3/metropt3_anomaly_example.json "$R/"
[ -f results/spark/equivalence_report.json ] && cp results/spark/equivalence_report.json "$R/"
mkdir -p "$R/scripts_figures"; cp src/benchmark_figures.py src/task_distribution.py src/selector.py "$R/scripts_figures/"
# journaux de diagnostic Spark de chaque exécution (petits fichiers seulement)
mkdir -p "$R/diagnostics_par_execution"
find "$RES/runs" \( -name "*_spark_diagnostics.json" -o -name "bench_*.json" \) -size -2000k -exec cp --parents {} "$R/diagnostics_par_execution/" \; 2>/dev/null || true
[ -f docs/essais_echoues.md ] && cp docs/essais_echoues.md "$R/"
cat > "$R/ESSAIS_ECHOUES_J4.md" <<'EOF'
# Essais échoués ou écartés (J4, J5)

- Exécution échouée : q1_files-ukdale_files-spark-s24-p4-P16-w60-r2 (statut error). Le journal ne contient que des messages
  d'arrêt de processus ; cause non établie (interruption manuelle ou arrêt externe probable ; 63 s, loin du délai de 900 s).
  Conservée dans runs.csv, exclue des statistiques (4 répétitions valides pour ce point).
- Semaine 12 : 1 732 fichiers téléchargés dont des fichiers d'une minute (3 Mo) mêlés aux fichiers horaires ; seuls les 141
  fichiers horaires sont utilisés. 650 adresses étaient en erreur de téléchargement (missing_urls.txt).
- Premier comptage de fichiers erroné (142 au lieu de 141, le fichier de calibration avait été compté) ; corrigé dans le rapport.
  Le total d'octets 28 354 292 429 incluait aussi la calibration (125 octets) : FLAC seuls = 28 354 292 304 octets.
- Exemple MetroPT-3 : la règle d'alerte fixée à l'avance ne déclenche aucune alerte ; seuil et règle non modifiés après le test.
- Essais préliminaires sur un fichier : Spark plus lent que Python mono-processus, plus lent encore au-delà de deux cœurs.
EOF
(cd "$R" && zip -qr ../Resultats_M2DSIR.zip .)
echo "OK : $OUT/Tests_M2DSIR.zip et $OUT/Resultats_M2DSIR.zip"
ls -lh "$OUT"/*.zip
