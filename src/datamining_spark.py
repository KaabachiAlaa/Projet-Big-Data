"""Traitement B en PySpark : variables temporelles pour le datamining.

Reproduit `src/datamining_features.py` (mêmes règles, mêmes colonnes, même ordre) avec des
fonctions de fenêtre Spark :

- la série est replacée sur la grille régulière complète des fenêtres (jointure externe avec
  une grille générée par `sequence`) : une fenêtre absente reste une ligne identifiable
  (`is_missing_window = True`, `n = 0`, indicateurs NULL), jamais supprimée ni interpolée ;
- `x_variation = x_t - x_(t-1)` (fenêtre immédiatement précédente de la grille) ;
- `x_hist_mean` : moyenne pondérée par n des h fenêtres STRICTEMENT antérieures de la grille
  (historique défini en durée, jamais en nombre de lignes) ;
- `x_vs_hist = x_t - x_hist_mean` ; `hist_n_windows`, `hist_complete`.

Passage à l'échelle : une fonction de fenêtre sans `partitionBy` ramène toute la série dans
une seule partition. C'est sans danger pour MetroPT-3 (~50 000 fenêtres) et un fichier UK-DALE
(3 600 fenêtres). Pour plusieurs fichiers UK-DALE, on partitionne par fichier
(`partition_cols=("file",)`) : chaque fichier est alors traité indépendamment, en parallèle.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from .common import METROPT3_WINDOW, UKDALE_SAMPLE_RATE, UKDALE_WINDOW_SIZE
from .datamining_features import _history_windows  # même validation de l'historique que la référence

import pandas as pd


def _clean(col: str):
    """Valeur numérique avec NaN ramené à NULL (la référence pandas ne distingue pas les deux)."""
    c = F.col(col)
    return F.when(F.isnan(c), F.lit(None).cast("double")).otherwise(c.cast("double"))


def temporal_features_spark(
    feats: DataFrame,
    pos_col: str,
    indicators: list[str],
    weight_col: str,
    history_windows: int,
    partition_cols: tuple[str, ...] = (),
    check_unique: bool = True,
) -> DataFrame:
    """Équivalent Spark de `temporal_features`.

    feats : traitement A, avec la colonne entière `pos_col` (position sur la grille régulière).
    Retourne le tableau sur la grille complète : colonnes de `feats` (même ordre), puis
    is_missing_window, prev_window_missing, <x>_variation/_hist_mean/_vs_hist, hist_n_windows,
    hist_complete.
    """
    if history_windows < 1:
        raise ValueError("history_windows doit être >= 1")
    keys = list(partition_cols)
    original_cols = list(feats.columns)

    if check_unique:
        dup = feats.groupBy(*keys, pos_col).count().filter(F.col("count") > 1).limit(1).count()
        if dup:
            raise ValueError("Positions de fenêtres dupliquées : clés non uniques")

    # --- grille régulière complète, par clé de partition ---------------------------------------
    bounds = (feats.groupBy(*keys) if keys else feats.groupBy()).agg(
        F.min(pos_col).alias("_lo"), F.max(pos_col).alias("_hi")
    )
    grid = bounds.select(*keys, F.explode(F.sequence(F.col("_lo"), F.col("_hi"))).alias(pos_col))
    d = grid.join(feats, on=keys + [pos_col], how="left")

    w = Window.partitionBy(*keys).orderBy(pos_col)
    past = w.rowsBetween(-history_windows, -1)  # h valeurs STRICTEMENT avant la ligne courante

    d = d.withColumn("is_missing_window", F.col(weight_col).isNull())
    present = (~F.col("is_missing_window")).cast("double")
    d = d.withColumn(weight_col, F.coalesce(F.col(weight_col), F.lit(0)).cast("long"))
    # pas de fenêtre précédente (début de série) => « précédente absente »
    d = d.withColumn(
        "prev_window_missing",
        ~F.lag((~F.col("is_missing_window")), 1, False).over(w),
    )

    for c in indicators:
        d = d.withColumn(c, _clean(c))
        x = F.col(c)
        wt = F.when(x.isNotNull(), F.col(weight_col)).otherwise(F.lit(0)).cast("double")
        num = F.coalesce(F.sum(F.coalesce(x, F.lit(0.0)) * wt).over(past), F.lit(0.0))
        den = F.coalesce(F.sum(wt).over(past), F.lit(0.0))
        hist = F.when(den > 0, num / den)  # NULL si aucun poids : jamais compté comme zéro
        d = (
            d.withColumn(f"{c}_variation", x - F.lag(x, 1).over(w))
            .withColumn(f"{c}_hist_mean", hist)
            .withColumn(f"{c}_vs_hist", x - F.col(f"{c}_hist_mean"))
        )

    d = d.withColumn(
        "hist_n_windows", F.coalesce(F.sum(present).over(past), F.lit(0.0)).cast("long")
    )
    d = d.withColumn("hist_complete", F.col("hist_n_windows") == F.lit(history_windows))

    triples = [f"{c}{s}" for c in indicators for s in ("_variation", "_hist_mean", "_vs_hist")]
    order = (
        keys
        + [c for c in original_cols if c not in keys]
        + ["is_missing_window", "prev_window_missing"]
        + triples
        + ["hist_n_windows", "hist_complete"]
    )
    # `pos_col` fait partie de original_cols pour UK-DALE (window_index) ; sinon il est temporaire.
    order = list(dict.fromkeys(order + ([pos_col] if pos_col not in order else [])))
    return d.select(*order).orderBy(*keys, pos_col)


# ------------------------------------------------------------------------------ MetroPT-3
def metropt3_datamining_spark(
    feats: DataFrame, history_minutes: float = 5.0, variables: list[str] | None = None
) -> DataFrame:
    """Traitement B sur les fenêtres MetroPT-3 (colonnes `window_start` timestamp, `n`, `<variable>_mean`)."""
    step_s = int(pd.Timedelta(METROPT3_WINDOW).total_seconds())
    unix = F.unix_timestamp(F.col("window_start"))
    origin = feats.agg(F.min(unix)).collect()[0][0]
    if origin is None:
        raise ValueError("Aucune fenêtre en entrée")
    if feats.filter(((unix - F.lit(origin)) % step_s) != 0).limit(1).count():
        raise ValueError("Fenêtres non alignées sur la grille de 5 minutes")

    cols = [f"{v}_mean" for v in variables] if variables else [c for c in feats.columns if c.endswith("_mean")]
    h = _history_windows(history_minutes, float(step_s))
    f = feats.withColumn("_pos", ((unix - F.lit(origin)) / step_s).cast("long"))
    out = temporal_features_spark(f, "_pos", cols, "n", h)
    out = out.withColumn("window_start", F.timestamp_seconds(F.lit(origin) + F.col("_pos") * step_s))
    first = ["window_start", "is_missing_window", "n"]
    return out.select(*first, *[c for c in out.columns if c not in first + ["_pos"]])


# -------------------------------------------------------------------------------- UK-DALE
def ukdale_datamining_spark(
    feats: DataFrame, history_minutes: float = 5.0, partition_cols: tuple[str, ...] = ()
) -> DataFrame:
    """Traitement B sur les fenêtres UK-DALE (`window_index`, `n_samples`, `i_rms`, `u_rms`, `p_mean`).

    Si `feats` contient une colonne `file`, passer partition_cols=("file",) : chaque fichier est
    une série indépendante (les fenêtres à cheval sur deux fichiers ne sont pas gérées, comme en J2).
    """
    window_seconds = UKDALE_WINDOW_SIZE / UKDALE_SAMPLE_RATE
    h = _history_windows(history_minutes, window_seconds)
    out = temporal_features_spark(
        feats, "window_index", ["i_rms", "u_rms", "p_mean"], "n_samples", h, partition_cols
    )
    out = out.withColumn("window_start_s", F.col("window_index") * F.lit(window_seconds))
    if "window_start_utc" in feats.columns:
        # origine t0 = début de la première fenêtre, déduit de la première ligne (comme la référence)
        t0 = (
            feats.groupBy(*partition_cols)
            .agg(
                F.min_by(
                    F.unix_timestamp(F.col("window_start_utc")) - F.col("window_start_s"),
                    F.col("window_index"),
                ).alias("_t0")
            )
        )
        out = out.join(t0, on=list(partition_cols), how="left") if partition_cols else out.crossJoin(t0)
        out = out.withColumn(
            "window_start_utc",
            F.date_format(
                F.timestamp_seconds(F.col("_t0") + F.col("window_start_s")), "yyyy-MM-dd HH:mm:ss"
            ),
        ).drop("_t0")
    out = out.withColumn("is_complete", F.coalesce(F.col("is_complete"), F.lit(False)))
    front = [
        c
        for c in [
            *partition_cols,
            "window_index",
            "window_start_s",
            "window_start_utc",
            "is_missing_window",
            "n_samples",
            "is_complete",
        ]
        if c in out.columns
    ]
    return out.select(*front, *[c for c in out.columns if c not in front]).orderBy(*partition_cols, "window_index")
