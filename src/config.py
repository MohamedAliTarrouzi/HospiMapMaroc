import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SUR_DATABRICKS = Path("/databricks").exists() or "DATABRICKS_RUNTIME_VERSION" in os.environ

if SUR_DATABRICKS:
    DATA_DIR = Path("/Volumes/workspace/default/hospimap")   # volume Unity Catalog
    RAW_DIR = DATA_DIR
else:
    DATA_DIR = ROOT / "data"
    RAW_DIR = DATA_DIR / "raw"          # fichiers d'origine

STREAM_DIR = DATA_DIR / "stream"    # fichiers déposés par le producteur de flux
OUTPUT_DIR = DATA_DIR / "output"    # résultats Spark (Parquet)

# Fichier téléchargé depuis data.gov.ma
XLSX_FILE = RAW_DIR / "liste-des-hopitaux-2025.xlsx"
XLSX_SHEET = "Hopitaux_2025"

# CSV produit par la collecte (lu ensuite par Spark)
CSV_FILE = RAW_DIR / "hopitaux_2025.csv"

# Lien vers la fiche du jeu de données (à compléter)
SOURCE_URL = "https://data.gov.ma/data/fr/dataset/..."  # TODO : coller le vrai lien

# Noms de colonnes simplifiés (sans accents ni espaces), plus pratiques en Spark SQL
COLUMNS = {
    "Région": "region",
    "Province/Délégation": "province",
    "Commune": "commune",
    "Etablissement hospitalier": "etablissement",
    "Catégorie": "categorie",
}

def _configurer_windows() -> None:
    """Corrige l'environnement Windows pour Spark (PATH, JAVA_HOME, HADOOP_HOME)."""
    if os.name != "nt":
        return

    # 1. Spark a besoin de cmd.exe, qui est dans C:\Windows\System32
    systemroot = os.environ.get("SystemRoot", r"C:\Windows")
    os.environ["PATH"] = f"{systemroot}\\System32;{systemroot};" + os.environ.get("PATH", "")

    # 2. Si JAVA_HOME est faux, on cherche un JDK installé
    java_home = os.environ.get("JAVA_HOME", "")
    if not (java_home and (Path(java_home) / "bin" / "java.exe").exists()):
        candidats = (
            sorted((Path.home() / ".jdk").glob("jdk-*"), reverse=True)
            + sorted(Path(r"C:\Program Files\Eclipse Adoptium").glob("jdk-*"), reverse=True)
            + sorted(Path(r"C:\Program Files\Java").glob("jdk-*"), reverse=True)
        )
        for c in candidats:
            if (c / "bin" / "java.exe").exists():
                os.environ["JAVA_HOME"] = str(c)
                break

    # 3. HADOOP_HOME : winutils.exe et hadoop.dll rangés dans projet_PBD/hadoop/bin
    hadoop_home = Path(__file__).resolve().parent.parent / "hadoop"
    if (hadoop_home / "bin" / "winutils.exe").exists():
        os.environ["HADOOP_HOME"] = str(hadoop_home)
        os.environ["PATH"] = f"{hadoop_home}\\bin;" + os.environ["PATH"]

_configurer_windows()