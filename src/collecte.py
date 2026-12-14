"""Étape 1 - Collecte.

Lit le fichier Excel téléchargé depuis data.gov.ma, vérifie son contenu,
renomme les colonnes et l'enregistre en CSV UTF-8 pour Spark.

Lancement (depuis la racine du projet) :
    python src/collecte.py
"""
import json
from datetime import datetime

import pandas as pd

from config import COLUMNS, CSV_FILE, RAW_DIR, SOURCE_URL, XLSX_FILE, XLSX_SHEET


def main() -> None:
    if not XLSX_FILE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {XLSX_FILE}\n"
            "Place le fichier téléchargé depuis data.gov.ma dans data/raw/."
        )

    # 1. Lecture du fichier Excel
    df = pd.read_excel(XLSX_FILE, sheet_name=XLSX_SHEET)

    # 2. Vérifications simples
    manquantes = set(COLUMNS) - set(df.columns)
    if manquantes:
        raise ValueError(f"Colonnes attendues absentes : {manquantes}")

    print(f"Lignes : {len(df)} | Colonnes : {len(df.columns)}")
    print(f"Valeurs manquantes : {int(df.isna().sum().sum())}")
    print(f"Doublons : {int(df.duplicated().sum())}")
    for col in COLUMNS:
        print(f"  - {col} : {df[col].nunique()} valeurs distinctes")

    # 3. Renommage des colonnes (noms simples pour Spark SQL)
    df = df.rename(columns=COLUMNS)

    # 4. Sauvegarde en CSV UTF-8
    df.to_csv(CSV_FILE, index=False, encoding="utf-8")
    print(f"\nCSV écrit : {CSV_FILE}")

    # 5. Métadonnées de la collecte (traçabilité pour le rapport)
    meta = {
        "source": SOURCE_URL,
        "fichier_origine": XLSX_FILE.name,
        "feuille": XLSX_SHEET,
        "date_collecte": datetime.now().isoformat(timespec="seconds"),
        "nb_lignes": len(df),
        "colonnes": list(df.columns),
    }
    meta_file = RAW_DIR / "metadata_collecte.json"
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Métadonnées écrites : {meta_file}")


if __name__ == "__main__":
    main()