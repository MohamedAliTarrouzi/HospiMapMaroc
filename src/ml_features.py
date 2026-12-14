"""Étape 4a - Construction de la table des variables (une ligne par province).

Entrée  : data/output/hopitaux_clean   (produit par preprocessing_sql.py)
Sortie  : data/output/features_province

Lancement :
    python src/ml_features.py
"""
from pyspark.sql import functions as F

from config import OUTPUT_DIR, SUR_DATABRICKS
from spark_session import get_spark

CATEGORIES = ["HPr", "HP", "HR", "HIR", "CRO", "CPU", "HPsyP", "HPsyR"]

# Jeu de variables complet (pour KMeans et BisectingKMeans)
FEATURES_COMPLETES = [f"nb_{c}" for c in CATEGORIES] + [
    "total", "nb_categories", "nb_communes",
]

# Jeu de variables réduit (pour GaussianMixture, qui supporte mal
# beaucoup de variables avec seulement 79 provinces)
FEATURES_REDUITES = [
    "total", "nb_categories", "niveau_regional", "niveau_local", "specialites",
]


def main() -> None:
    spark = get_spark("HospiMap - features")
    df = spark.read.parquet(str(OUTPUT_DIR / "hopitaux_clean"))

    # 1. Pivot : nombre d'hôpitaux de chaque catégorie par province
    pivot = (
        df.groupBy("region", "province")
        .pivot("categorie", CATEGORIES)
        .count()
        .na.fill(0)
    )
    for c in CATEGORIES:
        pivot = pivot.withColumnRenamed(c, f"nb_{c}")

    # 2. Indicateurs globaux par province
    globaux = df.groupBy("region", "province").agg(
        F.count("*").alias("total"),
        F.countDistinct("categorie").alias("nb_categories"),
        F.countDistinct("commune").alias("nb_communes"),
    )

    # 3. Variables regroupées (jeu réduit)
    features = (
        pivot.join(globaux, ["region", "province"])
        .withColumn("niveau_regional", F.col("nb_HR") + F.col("nb_HIR"))
        .withColumn("niveau_local", F.col("nb_HP") + F.col("nb_HPr"))
        .withColumn("specialites",
                    F.col("nb_CRO") + F.col("nb_CPU") + F.col("nb_HPsyP") + F.col("nb_HPsyR"))
    )

    # Toutes les variables en double (format attendu par MLlib)
    for c in set(FEATURES_COMPLETES + FEATURES_REDUITES):
        features = features.withColumn(c, F.col(c).cast("double"))

    features = features.orderBy("region", "province")
    features.write.mode("overwrite").parquet(str(OUTPUT_DIR / "features_province"))

    print(f"Table des variables : {features.count()} provinces")
    features.select("province", *FEATURES_REDUITES).show(10, truncate=False)
    features.select(*FEATURES_COMPLETES).summary("mean", "min", "max").show(truncate=False)

    
    if not SUR_DATABRICKS:
         spark.stop()   # sur Databricks, la session est partagée : on ne l'arrête pas

if __name__ == "__main__":
    main()
