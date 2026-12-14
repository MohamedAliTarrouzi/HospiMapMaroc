import argparse
import os
import time

import pandas as pd

from config import CSV_FILE, STREAM_DIR


def vider_dossier_stream() -> None:
    """Supprime les fichiers d'un ancien flux pour repartir de zéro."""
    STREAM_DIR.mkdir(parents=True, exist_ok=True)
    for f in STREAM_DIR.glob("*.csv"):
        f.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pause", type=float, default=10.0,
                        help="secondes entre deux fichiers")
    args = parser.parse_args()

    df = pd.read_csv(CSV_FILE, encoding="utf-8")
    vider_dossier_stream()

    regions = df["region"].unique()
    print(f"{len(regions)} régions à envoyer, une toutes les {args.pause} s\n")

    for i, region in enumerate(regions, start=1):
        lot = df[df["region"] == region]
        nom = f"lot_{i:02d}.csv"

        # Écriture atomique : on écrit dans un fichier temporaire caché puis on
        # le renomme. Spark ne voit donc jamais un fichier à moitié écrit.
        tmp = STREAM_DIR / f".{nom}.tmp"
        lot.to_csv(tmp, index=False, encoding="utf-8")
        os.replace(tmp, STREAM_DIR / nom)

        print(f"[{time.strftime('%H:%M:%S')}] {nom} : {region} ({len(lot)} hôpitaux)")
        if i < len(regions):
            time.sleep(args.pause)

    print("\nFlux terminé : toutes les régions ont été envoyées.")


if __name__ == "__main__":
    main()