import os
import sys
from pathlib import Path
import config  # noqa: F401  (corrige PATH et JAVA_HOME sous Windows)

os.environ["PYSPARK_PYTHON"] = sys.executable  # pour que Spark utilise le bon interpréteur Python
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable  # idem pour le driver


from pyspark.sql import SparkSession
from pyspark.sql.types import StringType, StructField, StructType


SCHEMA = StructType([
    StructField("region", StringType(), False),
     StructField("province", StringType(), False),
    StructField("commune", StringType(), False),
    StructField("etablissement", StringType(), False),
    StructField("categorie", StringType(), False),
])

def verifier_java() -> None:
    """Arrête le script avec un message clair si Java est introuvable."""
    java_home = os.environ.get("JAVA_HOME", "")
    exe = "java.exe" if os.name == "nt" else "java"
    if not java_home or not (Path(java_home) / "bin" / exe).exists():
        raise RuntimeError(
            f"Java introuvable. JAVA_HOME = '{java_home}'.\n"
            "Installe Java 17 et fais pointer JAVA_HOME vers le dossier du JDK "
            "(sans \\bin), puis redémarre VS Code."
        )



def get_spark(app_name: str) -> SparkSession:
    if "DATABRICKS_RUNTIME_VERSION" in os.environ:
        return SparkSession.builder.getOrCreate()   # Databricks fournit déjà Spark
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")  # petit volume de données
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")  # masque les avertissements bavards de Spark
    return spark