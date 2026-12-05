# J4 : diagnostic du goulot et campagnes contrôlées

## Périmètre
- Machine : environment/machine.txt. `local[p]` = p coeurs d'une seule machine ; le protocole multi-noeuds est
  décrit mais NON EXÉCUTÉ.
- Traitement A, UK-DALE maison 1, 141 fichiers FLAC horaires (environ 28 Go source) (manifests/ukdale_files.csv).
- B0 = Python 1 processus ; B0par = Python 4 processus ; Spark = local[4], P=16, w=60, AQE désactivé,
  cache() puis toPandas (B0 sans cache).
- duration_s = traitement seul ; le démarrage de Spark (~9-11 s) est rapporté à part (submit_duration_s).
- 3 répétitions par configuration ; médiane, min et max.

## Résultats q1_files (durée médiane, s)
| fichiers | B0 | B0par | Spark |
|---|---|---|---|
| 1 | 2,86 | 3,72 | 14,46 |
| 2 | 5,66 | 4,12 | 15,97 |
| 4 | 11,83 | 5,13 | 19,89 |
| 8 | 25,04 | 8,90 | 28,25 |
| 16 | 44,48 | 15,90 | 47,15 |
| 32 | 89,09 | 33,80 | 82,68 |
| 141 (complet) | 467,60 | 144,12 | 343,11 |

- Spark rejoint B0 vers 32 fichiers (82,7 s contre 89,1 s, écart de 7 %, du même ordre que la dispersion entre
  répétitions) ; sur le jeu complet Spark est 1,36 fois plus rapide que B0. Ce dernier résultat dépend d'un
  ralentissement de B0 au-delà de 32 fichiers (coût marginal 3,9 s/fichier contre 2,8 s entre 16 et 32), non
  expliqué à ce stade : il ne doit pas être présenté comme un gain établi.
- Spark reste plus lent que B0par à tous les volumes (rapport 3,9 à 2,4) ; aucun croisement observé.
- Coût p x T sur le jeu complet : B0 467,6 ; B0par 576,5 ; Spark 1372,4 noeuds-secondes (2,9 fois B0).

## Diagnostic
- Spark est limité par le CPU dans ses tâches : coeurs occupés à 98 % sur le jeu complet (executor_run_s /
  (p x durée)), contre 67 % à 1 fichier (démarrage).
- Shuffle environ 0,7 Mo par fichier, spill nul : le shuffle n'est pas le goulot.
- Coût CPU par fichier : B0 environ 3-4 s, B0par environ 4,5 s, Spark environ 9,5 s-coeur.
- À p=1 (q2_files, 16 fichiers), Spark consomme 117 s-coeur contre 44,3 s pour B0 : surcoût intrinsèque au chemin
  Spark (2,6 fois). De p=1 à p=4 le CPU total augmente de 34 % (contention sur une machine), comme B0par (+35 %).
- Cause précise du surcoût intrinsèque (sérialisation Arrow/pandas, démarrage des workers Python, code de
  features) : hypothèse non mesurée.

## Résultats q2_files (16 fichiers, p x P)
- H1 : à P=16, speedup 1,78 (p=2) et 2,69 (p=4) ; efficacité 89 % et 67 % ; coût p x T 120,8 / 135,8 / 179,9
  noeuds-secondes. Gain de durée sous-linéaire, au prix de plus de ressources.
- H2 : à p fixé la durée augmente avec P (p=4 : 45,0 / 48,5 / 52,0 s pour P=16/64/256), tâches 92 / 332 / 1292,
  octets échangés 6 à 11 Mo, pas de spill : surcoût d'ordonnancement, pas de transfert. Meilleur P testé = 16
  (borne basse de la grille) ; P < 16 non testé.

## Limites
- Un logement, une machine, local[p] et non un cluster ; 3 répétitions, pas d'intervalle de confiance.
- Variables OMP/MKL/OPENBLAS fixées à 1 pour B0 et B0par seulement (voir le contrôle de threads, q1_threads.log).
- executor_run_s inclut les jobs de quality_report exécutés après la mesure (borne supérieure).
- Les lots q1_files et q2_files commencent au fichier 1 : exploration seulement, non utilisés pour régler la règle.

## Conclusion J4
Goulot : calcul CPU dans les tâches Spark, pas le shuffle. Sur cette machine le distribué ne réduit jamais le coût
et ne bat B0par à aucun volume ; il ne réduit le délai par rapport à B0 qu'à partir d'environ 32 fichiers, avec la
réserve ci-dessus.
