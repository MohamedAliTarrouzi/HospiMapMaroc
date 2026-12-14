"""Étape 1 - Vérification : Spark démarre et lit le CSV de la collecte.

Lancement (depuis la racine du projet) :
    python src/verif_spark.py
"""
import os
import subprocess
import sys
from pathlib import Path

# Windows : Spark cherche "python3", qui n'existe pas. On lui donne le Python du .venv.
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql.types import StringType, StructField, StructType

from config import CSV_FILE

# Schéma fixe : on le réutilisera tel quel pour le streaming (étape 2)
SCHEMA = StructType([
    StructField("region", StringType(), False),
    StructField("province", StringType(), False),
    StructField("commune", StringType(), False),
    StructField("etablissement", StringType(), False),
    StructField("categorie", StringType(), False),
])


def verifier_environnement() -> None:
    """Affiche Python, Java et Hadoop, et s'arrête avec un message clair si Java manque."""
    print(f"Python      : {sys.executable}")

    java_home = os.environ.get("JAVA_HOME", "")
    exe = "java.exe" if os.name == "nt" else "java"
    java_exe = Path(java_home) / "bin" / exe
    print(f"JAVA_HOME   : {java_home or '(non défini)'}")

    if not java_home or not java_exe.exists():
        raise RuntimeError(
            "Java introuvable.\n"
            "Installe Java 17 (Temurin, adoptium.net) et fais pointer JAVA_HOME vers "
            "le dossier du JDK, SANS \\bin à la fin. Exemple :\n"
            '  setx JAVA_HOME "C:\\Program Files\\Eclipse Adoptium\\jdk-17.0.13.11-hotspot"\n'
            "Puis ferme et rouvre VS Code."
        )

    # Version de Java (java -version écrit sur la sortie d'erreur)
    version = subprocess.run([str(java_exe), "-version"], capture_output=True, text=True)
    print(f"Java        : {version.stderr.splitlines()[0]}")

    if not CSV_FILE.exists():
        raise FileNotFoundError(f"CSV introuvable : {CSV_FILE}\nLance d'abord : python src/collecte.py")

    # HADOOP_HOME n'est pas nécessaire ici (lecture seulement), mais le sera
    # pour écrire des fichiers Parquet sous Windows (étapes suivantes)
    if os.name == "nt":
        hadoop = os.environ.get("HADOOP_HOME", "")
        ok = hadoop and (Path(hadoop) / "bin" / "winutils.exe").exists()
        print(f"HADOOP_HOME : {hadoop or '(non défini)'}"
              f"{'' if ok else '  <- à configurer avant l étape 3 (winutils.exe)'}")
    print()


def main() -> None:
    verifier_environnement()

    spark = (
        SparkSession.builder
        .appName("HospiMap - verification")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")  # petit volume de données
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    print(f"Spark {spark.version} démarré\n")

    df = spark.read.csv(str(CSV_FILE), header=True, schema=SCHEMA, encoding="UTF-8")
    df.printSchema()
    print(f"Nombre de lignes lues par Spark : {df.count()}")
    df.show(5, truncate=False)

    # Première requête Spark SQL pour vérifier que tout fonctionne
    df.createOrReplaceTempView("hopitaux")
    spark.sql("""
        SELECT categorie, COUNT(*) AS nb
        FROM hopitaux
        GROUP BY categorie
        ORDER BY nb DESC
    """).show()

    spark.stop()


if __name__ == "__main__":
    main()