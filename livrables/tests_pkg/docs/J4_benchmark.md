# J4 : banc de mesure Python local (B0) contre PySpark (B1)

Traitement A seul, UK-DALE (un FLAC d'une heure, découpé en lots de 900 s, 1800 s et fichier entier : rapport 4) et
MetroPT-3 (fichier entier). Chaque exécution est un processus distinct, avec limite de temps. Une ligne par exécution
dans `results/benchmarks/runs.csv`, échecs compris. Le banc est reprenable : relancer la même commande ne refait pas les
exécutions déjà réussies.

## Facteurs
| Facteur | Valeurs | Option |
|---|---|---|
| Volume V (secondes de signal UK-DALE) | 900, 1800, entier (0) | `--sizes` |
| Cœurs locaux p (`local[p]`) | 1, 2, 4 | `--ps` |
| Partitions de shuffle P | 16, 64, 256 | `--Ps` |
| Secondes décodées par tâche W (tâches de lecture Q) | 60 (grille) ; 10 à 3600 (campagne q_effect) | `--ws` |
| Répétitions | 3 (pilote et grille), 5 (MetroPT-3) | `--reps` |

B0 : Python par blocs (code de J2), 1 fil de calcul (OMP/MKL/OPENBLAS = 1). Spark : AQE désactivé, mêmes
règles que J3. L'équivalence de chaque sortie Spark avec la sortie B0 du même volume est vérifiée (tolérance J1).

## Mesures enregistrées
`duration_s` (traitement seul, après création de la session), `submit_duration_s` (de la soumission à la sortie, démarrage
de Python et de la JVM inclus), mémoire résidente maximale de l'arbre de processus (`peak_rss_mb`), jobs, étapes, tâches.

## Commandes
```bash
python -m src.benchmark --campaign pilot --dry-run      # plan, sans exécuter
python -m src.benchmark --campaign pilot                # pilote : 9 exécutions
python -m src.benchmark --campaign ukdale_grid          # grille : 81 Spark + 9 B0
python -m src.benchmark --campaign q_effect             # effet du nombre de tâches de lecture
python -m src.benchmark --campaign metropt3             # référence locale équitable, 5 répétitions
python -m src.benchmark_figures                         # summary.csv, speedup.csv, essais_echoues.csv, figures
```

## Conditions de mesure
Branché sur secteur, mode économie d'énergie désactivé, aucun autre programme lourd ouvert pendant les mesures,
même machine pour toutes les exécutions. Le cache du système n'est pas vidé : à publier comme limite.
