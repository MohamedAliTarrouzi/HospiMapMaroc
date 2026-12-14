"""Étape 2b - Ingestion en temps réel avec Spark Structured Streaming.

Lit en continu les fichiers déposés dans data/stream/ par producteur_flux.py
et met à jour, à chaque micro-batch :
  - data/output/stream_agg       : nombre d'hôpitaux par région et catégorie
  - data/output/stream_progress  : historique des micro-batchs (pour le graphique)

Lancement (dans un 2e terminal, AVANT le producteur) :
    python src/streaming.py              # s'arrête après 180 s
    python src/streaming.py --duree 60
"""
import argparse
import shutil
from datetime import datetime

from pyspark.sql import DataFrame, functions as F

from config import OUTPUT_DIR, STREAM_DIR
from spark_session import SCHEMA, get_spark

AGG_PATH = str(OUTPUT_DIR / "stream_agg")
PROGRESS_PATH = str(OUTPUT_DIR / "stream_progress")
CHECKPOINT = str(OUTPUT_DIR / "_checkpoint_stream")


def traiter_batch(batch_df: DataFrame, batch_id: int) -> None:
    """Appelée par Spark à chaque micro-batch (mode 'complete' : état cumulé)."""
    if batch_df.isEmpty():
        return

    # 1. Agrégat cumulé région × catégorie, réécrit à chaque batch
    batch_df.write.mode("overwrite").parquet(AGG_PATH)

    # 2. Une ligne d'historique : combien d'hôpitaux reçus au total à ce batch
    spark = batch_df.sparkSession
    total = batch_df.agg(F.sum("nb_hopitaux")).first()[0]
    nb_regions = batch_df.select("region").distinct().count()
    ligne = spark.createDataFrame(
        [(batch_id, datetime.now().strftime("%H:%M:%S"), int(total), nb_regions)],
        "batch_id INT, heure STRING, total_hopitaux INT, nb_regions INT",
    )
    ligne.write.mode("append").parquet(PROGRESS_PATH)

    print(f"[batch {batch_id}] {total} hôpitaux reçus, {nb_regions} régions")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duree", type=int, default=180,
                        help="durée d'écoute du flux en secondes")
    args = parser.parse_args()

    spark = get_spark("HospiMap - streaming")
    STREAM_DIR.mkdir(parents=True, exist_ok=True)

    # On repart d'un état propre à chaque lancement
    for p in (AGG_PATH, PROGRESS_PATH, CHECKPOINT):
        shutil.rmtree(p, ignore_errors=True)

    # 1. Source : nouveaux fichiers CSV du dossier data/stream/
    flux = (
        spark.readStream
        .schema(SCHEMA)
        .option("header", True)
        .option("maxFilesPerTrigger", 1)   # 1 fichier = 1 micro-batch
        .csv(str(STREAM_DIR))
    )

    # 2. Transformation en continu : comptage par région et catégorie
    agg = (
        flux.groupBy("region", "categorie")
        .agg(F.count("*").alias("nb_hopitaux"))
    )

    # 3. Sortie : foreachBatch pour écrire en Parquet (lu par l'application)
    query = (
        agg.writeStream
        .outputMode("complete")
        .foreachBatch(traiter_batch)
        .option("checkpointLocation", CHECKPOINT)
        .trigger(processingTime="5 seconds")
        .start()
    )

    print(f"Écoute de {STREAM_DIR} pendant {args.duree} s... "
          "Lance maintenant producteur_flux.py dans un autre terminal.")
    query.awaitTermination(timeout=args.duree)
    query.stop()
    spark.stop()
    print("Streaming arrêté.")


if __name__ == "__main__":
    main()