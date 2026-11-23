# J3 : passage de Python à PySpark

Objectif : reproduire les traitements A et B de J2 avec Spark (DataFrame / SQL) et **prouver** que les
deux versions donnent les mêmes résultats (mêmes fenêtres, mêmes effectifs, mêmes statistiques) avec la
tolérance figée en J1 : `|v - r| <= 1e-9 + 1e-9 |r|`, `r` = référence Python.
Les règles de `audit_rules.md` sont reprises telles quelles ; ce document ne décrit que ce que Spark ajoute.

## 1. Fichiers ajoutés

```
src/spark_common.py         session Spark (UTC, ANSI off, partitions réglables), conversion Spark -> pandas
src/metropt3_spark.py       MetroPT-3 : traitement A (+ rapport de qualité) puis B, ligne de commande
src/ukdale_spark.py         UK-DALE : décodage FLAC distribué + traitement A puis B, ligne de commande
src/datamining_spark.py     traitement B générique (grille complète + fonctions de fenêtre)
src/compare_python_spark.py rapport d'équivalence sur les CSV (results/ vs results/spark/)
tests/conftest.py           fixture `spark` (tests ignorés si Java/PySpark absents)
tests/test_spark_metropt3.py     20 tests A
tests/test_spark_ukdale.py       27 tests A
tests/test_spark_datamining.py   16 tests B
tests/test_spark_real_data.py    6 tests sur les vrais fichiers (comparés aux CSV de J2)
```
Aucun fichier de J2 n'est modifié. La référence Python reste la vérité de comparaison.

## 2. Installation

Ajouter `pyspark==4.3.0` et `pyarrow==26.0.1` à `requirements.txt` (voir `requirements_j3.txt`), puis `pip install -r requirements.txt`.
Java 17 ou plus est requis (`java -version`). Sous Windows, si une erreur mentionne `HADOOP_HOME` / `winutils`,
c'est lié à l'écriture via Hadoop : les scripts écrivent les résultats avec pandas (pas de winutils nécessaire) ;
la lecture de fichiers locaux fonctionne normalement.
PySpark 4.3 avertit que pandas 3 n'est pas entièrement supporté : utiliser **pandas 2.3.3** (version de J1) pour J3.
Python 3.13 est la version testée ; Python 3.14 n'a pas été validé.

## 3. Exécution

```bash
# MetroPT-3 : A puis B  -> results/spark/metropt3/
python -m src.metropt3_spark --input "data/metropt3/MetroPT3(AirCompressor).csv"
# UK-DALE : décodage + A puis B -> results/spark/ukdale/
python -m src.ukdale_spark --input data/ukdale/vi-1363392000_236972.flac --calibration data/ukdale/calibration_house_1.cfg
# Équivalence sur les fichiers produits -> results/spark/equivalence_report.json
python -m src.compare_python_spark
# Tests
python -m pytest                       # tout (J2 + J3)
python -m pytest -k "not real_data"    # sans les vrais fichiers
python -m pytest tests/test_spark_real_data.py   # seulement la comparaison sur les vrais fichiers
```
Options utiles à J4 : `--master local[1|2|4]`, `--shuffle-partitions 16|64|256`, `--driver-memory`,
`--block-windows N` et `--preaggregate` (UK-DALE). Chaque exécution écrit `*_spark_run.json` (réglages Spark, durées indicatives).
Les résultats Python de J2 (`python -m src.metropt3_reference ...`, etc.) doivent exister avant `compare_python_spark`.

## 4. Correspondance Python -> Spark

| Notion | Référence Python (J2) | Version Spark (J3) |
|---|---|---|
| Fenêtre MetroPT-3 | `dt.floor("5min")` | `floor(unix_timestamp / 300) * 300` (borne basse incluse) |
| Effectif `n` | lignes de la fenêtre | `count(1)` |
| Moyenne / max | moments par bloc, fusion de Chan | `avg`, `max` (NULL ignorés) |
| Écart-type population | `m2 / n` | `stddev_pop` (jamais `stddev`, qui divise par n-1) |
| Valeur illisible / vide / NaN | `to_numeric(errors="coerce")` | `cast("double")` avec ANSI désactivé, NaN -> NULL |
| Horodatage illisible | NaT, ligne écartée et comptée | NULL, ligne écartée et comptée |
| Format de date | détecté sur 1000 lignes | même détection, motif Spark équivalent |
| Lecture par blocs | `read_csv(chunksize=...)` | partitions de fichier Spark |
| Décodage FLAC | blocs `soundfile` | `mapInPandas` : chaque tâche fait `seek` sur son bloc |
| Fenêtre UK-DALE | `(début + i) // 16000` | `sample_idx DIV 16000`, blocs alignés sur les fenêtres |
| Sommes UK-DALE | `bincount` | `sum(i*i)`, `sum(u*u)`, `sum(u*i)` après calibration |
| Grille complète (B) | `reindex(RangeIndex)` | jointure externe avec `explode(sequence(min, max))` |
| Variation (B) | `x - x.shift(1)` | `x - lag(x, 1)` |
| Historique pondéré (B) | somme glissante des h valeurs strictement antérieures | `sum(...) OVER (ROWS BETWEEN h PRECEDING AND 1 PRECEDING)` |

## 5. Choix qui comptent pour l'équivalence

- **Fuseau UTC** forcé dans la session : les horodatages du CSV n'ont pas de fuseau et sont utilisés tels quels (règle J2). Sans cela, les bornes de fenêtres bougeraient avec le fuseau du poste.
- **ANSI désactivé** : Spark 4 le active par défaut et ferait échouer le job sur une valeur illisible au lieu de la traiter comme manquante.
- **AQE désactivé** par défaut : `spark.sql.shuffle.partitions` a alors un effet réel et mesurable (J4).
- Le résultat ne doit pas dépendre du nombre de partitions : testé avec 1, 7 et 64 partitions de shuffle et des fichiers lus en plusieurs partitions (une fenêtre à cheval sur deux partitions est recombinée : exemple du guide, moyenne 64 et non 63,5).
- Les datetime pandas passent par du texte avant d'entrer ou de sortir de Spark (pas de conversion implicite dépendant du fuseau local). La suite complète passe avec `TZ=Africa/Lagos`.

## 6. Résultats de l'équivalence

Tests sur données synthétiques : voir `tests/test_spark_*.py` (63 tests). Chaque test exécute la référence Python et Spark sur le même
jeu de données puis appelle `compare_results` (clés, nombre de lignes, colonnes, valeurs).
Les tests ont été vérifiés par injection de défauts : `stddev` à la place de `stddev_pop`, plancher remplacé par un arrondi,
historique incluant la ligne courante, mauvaise somme UK-DALE : chaque défaut fait échouer au moins un test.

Résultats sur les VRAIS fichiers (à compléter après exécution de `python -m src.compare_python_spark`) :

| Jeu | Traitement | Fenêtres Python | Fenêtres Spark | Écart absolu max | Équivalent |
|---|---|---|---|---|---|
| MetroPT-3 | A | | | | |
| MetroPT-3 | B | | | | |
| UK-DALE | A | | | | |
| UK-DALE | B | | | | |

Remarque : l'écart *relatif* maximal est sans signification près de zéro (variations et écarts à l'historique proches de 0) ;
le critère retenu est la règle J1 (absolue + relative).

## 7. Limites et points ouverts

1. `excluded_values` (journal ligne par ligne des valeurs exclues) n'est pas reproduit en Spark : seuls les totaux (`excluded_total`, `invalid_or_missing`, `rows_bad_timestamp`) le sont, car Spark n'a pas de numéro de ligne natif.
2. Traitement B : une fonction de fenêtre sans `partitionBy` ramène la série dans une partition. Sans danger ici (≈ 60 000 fenêtres MetroPT-3, 3 600 par fichier UK-DALE) ; pour plusieurs fichiers UK-DALE on partitionne par fichier. À discuter si J4 monte à des centaines de fichiers.
3. UK-DALE : les fenêtres à cheval sur deux fichiers ne sont pas gérées (comme en J2) ; chaque fichier est une série indépendante.
4. L'ordre de sommation des flottants diffère entre pandas/NumPy et Spark : les résultats ne sont pas identiques au dernier bit mais très en dessous de 1e-9.
5. `non_monotonic_steps` et `adjacent_duplicate_timestamps` supposent l'ordre de lecture du fichier (un seul CSV) et utilisent une fenêtre non partitionnée : à désactiver (`with_order_checks=False`) pour de très gros volumes.
6. Les durées affichées par les scripts sont indicatives (machine locale, sans cluster) ; les benchmarks sont l'objet de J4.

## 8. Préparation de J4

- Paramètres de balayage déjà exposés : `--master` (nœuds simulés), `--shuffle-partitions`, volume (liste de FLAC).
- UK-DALE : `--preaggregate` permet d'isoler le coût du décodage et du transfert JVM/Python de celui de l'agrégation Spark ; `--block-windows` règle la taille des tâches.
- Les métriques shuffle et spill se lisent dans l'interface Spark (port 4040) ou le journal d'événements ; à activer avant J4.

## 9. Liste de contrôle J3

- [ ] `python -m pytest` : tout est vert (J2 + J3)
- [ ] scripts Python J2 exécutés sur les vrais fichiers (résultats dans `results/`)
- [ ] scripts Spark exécutés sur les vrais fichiers (résultats dans `results/spark/`)
- [ ] `python -m src.compare_python_spark` : `all_equivalent = true`, tableau de la section 6 rempli
- [ ] `pip freeze` final ajouté à la documentation
