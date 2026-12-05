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
