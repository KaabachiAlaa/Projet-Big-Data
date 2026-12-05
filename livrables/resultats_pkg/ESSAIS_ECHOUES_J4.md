# Essais échoués ou écartés (J4, J5)

- Exécution échouée : q1_files-ukdale_files-spark-s24-p4-P16-w60-r2 (statut error). Le journal ne contient que des messages
  d'arrêt de processus ; cause non établie (interruption manuelle ou arrêt externe probable ; 63 s, loin du délai de 900 s).
  Conservée dans runs.csv, exclue des statistiques (4 répétitions valides pour ce point).
- Semaine 12 : 1 732 fichiers téléchargés dont des fichiers d'une minute (3 Mo) mêlés aux fichiers horaires ; seuls les 141
  fichiers horaires sont utilisés. 650 adresses étaient en erreur de téléchargement (missing_urls.txt).
- Premier comptage de fichiers erroné (142 au lieu de 141, le fichier de calibration avait été compté) ; corrigé dans le rapport.
- Exemple MetroPT-3 : la règle d'alerte fixée à l'avance ne déclenche aucune alerte ; seuil et règle non modifiés après le test.
- Essais préliminaires sur un fichier : Spark plus lent que Python mono-processus, plus lent encore au-delà de deux cœurs.
