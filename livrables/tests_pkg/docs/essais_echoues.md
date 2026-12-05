# J3 : essais échoués, anomalies rencontrées et corrections

Liste conservée pour le dossier « Résultats » (exigence du cahier des charges). Aucune configuration Spark
n'a produit de résultat faux sur les vrais fichiers ; ce sont des écarts détectés par les tests ou à l'installation.

| # | Constat | Cause | Correction |
|---|---|---|---|
| 1 | Spark ne lit pas le FLAC | Aucun lecteur FLAC natif | Décodage par `soundfile` dans des tâches `mapInPandas`, blocs alignés sur 16 000 échantillons |
| 2 | Spark 4 échoue sur une valeur illisible | Mode ANSI actif par défaut | `spark.sql.ansi.enabled=false` : `cast` donne NULL, comme la référence Python |
| 3 | Horodatage non conforme : comportement différent de Python | Politique d'analyse des dates de Spark 4 | `spark.sql.legacy.timeParserPolicy=CORRECTED` (NULL, ligne écartée et comptée) |
| 4 | Écart-type différent de Python | `stddev` (diviseur n-1) au lieu de `stddev_pop` | `stddev_pop` partout |
| 5 | Premier et dernier horodatage dépendaient du fuseau de la machine | Conversion Spark -> pandas dans le fuseau local | Formatage côté Spark (`date_format`) en UTC, relu en `datetime64` ; test passé avec un autre fuseau |
| 6 | Test d'égalité exacte (`==`) en échec | Ordre de sommation des flottants différent (~1e-14) | Comparaison avec la tolérance fixée `1e-9 + 1e-9 \|r\|` |
| 7 | Écarts de 1 ulp à la relecture des CSV de référence | Lecteur rapide de pandas | `read_csv(float_precision="round_trip")` |
| 8 | « Écart relatif max » affichait 1,0 puis 4,3e+286 | Division par une référence proche de 0 | Remplacé par la « tolérance utilisée max » (doit rester <= 1) |
| 9 | `KeyError: 'excluded_total'` dans le test de qualité réel | Rapport de qualité de J2 produit par une ancienne version du code | Le test compare les champs présents et déduit `excluded_total` des compteurs |
| 10 | `ModuleNotFoundError: pyspark` | `pip install -r requirements.txt` non exécuté | Installation faite ; versions figées (pyspark 4.3.0, pyarrow 26.0.1, pandas 2.3.3) |
| 11 | Avertissement PySpark sur pandas 3 | pandas 3 non entièrement supporté par PySpark 4.3 | pandas 2.3.3 conservé |
| 12 | `.venvScriptsactivate: command not found` | Barres inverses dans Git Bash | `source .venv/Scripts/activate` |
| 13 | `KeyboardInterrupt` et tests « deselected » après une exécution Spark | Messages parasites de fin de processus Windows (« SUCCESS: process terminated ») | Relancer les commandes une par une ; rouvrir le terminal si besoin |
| 14 | Avertissement `winutils.exe` / `HADOOP_HOME` | Hadoop sous Windows | Sans effet : les résultats sont écrits avec pandas, pas par Hadoop |
| 15 | `git pull origin main` proposé par erreur | J2 est sur `master`, J1 sur `main` | Branche `j3-pyspark` créée depuis `master` |

Hors périmètre J3 : les essais de configuration (nombre de nœuds, partitions) et leurs échecs éventuels seront
consignés en J4 dans le même format.

## J4
- q1_files : 63 exécutions, 0 échec, 0 dépassement de délai.
- q2_files : 30 exécutions, 0 échec, 0 dépassement de délai.
- Anomalie : coût marginal de B0 plus élevé au-delà de 32 fichiers ; à expliquer (taille des fichiers, charge machine).
