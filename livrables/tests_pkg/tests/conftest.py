"""Fixtures partagées des tests PySpark (J3).

Si PySpark ou Java sont absents, les tests Spark sont IGNORÉS (skip) : les 71 tests de la
référence Python ne dépendent pas de Spark et continuent de passer.
"""
import pytest


@pytest.fixture(scope="session")
def spark():
    pytest.importorskip("pyspark")
    from src.spark_common import get_spark

    try:
        s = get_spark(master="local[2]", shuffle_partitions=4, driver_memory="2g",
                      app_name="tests-j3", ui=False)
        s.range(1).count()  # force le démarrage de la JVM : échoue proprement si Java manque
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"Spark indisponible (Java 17+ requis) : {exc}")
    yield s
    s.stop()


@pytest.fixture(autouse=True)
def _restore_spark_conf(request):
    """Remet les réglages modifiés par un test (partitions, taille de lecture) à leur valeur."""
    if "spark" not in request.fixturenames:
        yield
        return
    s = request.getfixturevalue("spark")
    keep = {k: s.conf.get(k) for k in ("spark.sql.shuffle.partitions", "spark.sql.files.maxPartitionBytes")}
    yield
    for k, v in keep.items():
        s.conf.set(k, v)
