"""Étape 3 - Prétraitement et analyses avec Spark SQL.

1. Nettoyage et transformation des données (table hopitaux_clean)
2. Requêtes et agrégations décisionnelles
Tous les résultats sont écrits en Parquet dans data/output/.

Lancement :
    python src/preprocessing_sql.py
"""
from config import CSV_FILE, OUTPUT_DIR, SUR_DATABRICKS
from spark_session import SCHEMA, get_spark


def ecrire(df, nom: str) -> None:
    df.write.mode("overwrite").parquet(str(OUTPUT_DIR / nom))
    print(f"  -> data/output/{nom} ({df.count()} lignes)")


def main() -> None:
    spark = get_spark("HospiMap - pretraitement SQL")

    brut = spark.read.csv(str(CSV_FILE), header=True, schema=SCHEMA, encoding="UTF-8")
    brut.createOrReplaceTempView("hopitaux_brut")

    # ------------------------------------------------------------------
    # 1. NETTOYAGE ET TRANSFORMATION
    # ------------------------------------------------------------------
    clean = spark.sql(r"""
        WITH etape1 AS (
            SELECT
                trim(region)                                   AS region,
                trim(province)                                 AS province,
                trim(commune)                                  AS commune_brute,
                -- Harmonisation des noms : Mohamed/Mohammed -> Mohammed, Vi -> VI
                regexp_replace(
                    regexp_replace(trim(etablissement), '(?i)\\bmohamm?ed\\b', 'Mohammed'),
                    '\\bVi\\b', 'VI')                          AS etablissement,
                trim(categorie)                                AS categorie
            FROM hopitaux_brut
        )
        SELECT
            region,
            province,
            -- Nom de la commune sans le suffixe "(Mun.)" / "(Arrond.)"
            trim(regexp_replace(commune_brute, '\\s*\\(.*\\)\\s*$', '')) AS commune,
            CASE
                WHEN commune_brute LIKE '%(Mun.)%'    THEN 'Municipalité'
                WHEN commune_brute LIKE '%(Arrond.)%' THEN 'Arrondissement'
                ELSE 'Commune rurale'
            END AS type_commune,
            etablissement,
            categorie,
            CASE categorie
                WHEN 'HPr'   THEN 'Hôpital de proximité'
                WHEN 'HP'    THEN 'Hôpital provincial'
                WHEN 'HR'    THEN 'Hôpital régional'
                WHEN 'HIR'   THEN 'Hôpital interrégional / universitaire'
                WHEN 'CRO'   THEN 'Centre régional d''oncologie'
                WHEN 'CPU'   THEN 'Centre psychiatrique universitaire'
                WHEN 'HPsyP' THEN 'Hôpital psychiatrique provincial'
                WHEN 'HPsyR' THEN 'Hôpital psychiatrique régional'
                ELSE 'Autre'
            END AS categorie_libelle,
            CASE
                WHEN categorie = 'HPr'                         THEN 'Local'
                WHEN categorie = 'HP'                          THEN 'Provincial'
                WHEN categorie IN ('HR', 'HIR')                THEN 'Régional'
                ELSE 'Spécialisé'
            END AS niveau_soin
        FROM etape1
        WHERE region IS NOT NULL AND categorie IS NOT NULL
    """).dropDuplicates()

    clean.createOrReplaceTempView("hopitaux")
    print("Table nettoyée :")
    ecrire(clean, "hopitaux_clean")

    # ------------------------------------------------------------------
    # 2. REQUÊTES ET AGRÉGATIONS
    # ------------------------------------------------------------------
    requetes = {
        # Nombre d'hôpitaux et diversité par région
        "par_region": """
            SELECT region,
                   COUNT(*)                   AS nb_hopitaux,
                   COUNT(DISTINCT province)   AS nb_provinces,
                   COUNT(DISTINCT categorie)  AS nb_categories
            FROM hopitaux
            GROUP BY region
            ORDER BY nb_hopitaux DESC
        """,
        # Répartition nationale des catégories
        "par_categorie": """
            SELECT categorie, categorie_libelle, niveau_soin,
                   COUNT(*) AS nb_hopitaux,
                   ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pourcentage
            FROM hopitaux
            GROUP BY categorie, categorie_libelle, niveau_soin
            ORDER BY nb_hopitaux DESC
        """,
        # Tableau croisé région × niveau de soin
        "region_niveau": """
            SELECT * FROM (
                SELECT region, niveau_soin FROM hopitaux
            ) PIVOT (COUNT(*) FOR niveau_soin IN
                     ('Local' AS local, 'Provincial' AS provincial,
                      'Régional' AS regional, 'Spécialisé' AS specialise))
            ORDER BY region
        """,
        # Profil de chaque province
        "par_province": """
            SELECT region, province,
                   COUNT(*)                  AS nb_hopitaux,
                   COUNT(DISTINCT categorie) AS nb_categories,
                   COUNT(DISTINCT commune)   AS nb_communes,
                   MAX(CASE WHEN niveau_soin = 'Régional' THEN 1 ELSE 0 END) AS a_hopital_regional
            FROM hopitaux
            GROUP BY region, province
            ORDER BY nb_hopitaux DESC
        """,
        # Provinces qui n'ont qu'un seul hôpital
        "provinces_un_seul_hopital": """
            SELECT region, province, MAX(categorie) AS categorie
            FROM hopitaux
            GROUP BY region, province
            HAVING COUNT(*) = 1
            ORDER BY region, province
        """,
        # Couverture des spécialités par région (oncologie, psychiatrie)
        "specialites_par_region": """
            SELECT region,
                   SUM(CASE WHEN categorie = 'CRO' THEN 1 ELSE 0 END)                       AS oncologie,
                   SUM(CASE WHEN categorie IN ('CPU','HPsyP','HPsyR') THEN 1 ELSE 0 END)    AS psychiatrie,
                   SUM(CASE WHEN categorie = 'HIR' THEN 1 ELSE 0 END)                       AS universitaire
            FROM hopitaux
            GROUP BY region
            ORDER BY region
        """,
    }

    print("\nAgrégations :")
    for nom, sql in requetes.items():
        # na.fill(0) : une case vide du PIVOT signifie « 0 hôpital »
        ecrire(spark.sql(sql).na.fill(0), nom)

    # Aperçu dans le terminal
    print("\nRégions sans centre d'oncologie (CRO) ou sans structure psychiatrique :")
    spark.sql("""
        SELECT region,
               SUM(CASE WHEN categorie = 'CRO' THEN 1 ELSE 0 END)                    AS oncologie,
               SUM(CASE WHEN categorie IN ('CPU','HPsyP','HPsyR') THEN 1 ELSE 0 END) AS psychiatrie
        FROM hopitaux
        GROUP BY region
        HAVING oncologie = 0 OR psychiatrie = 0
        ORDER BY region
    """).show(truncate=False)

    if not SUR_DATABRICKS:
        spark.stop()   # sur Databricks, la session est partagée : on ne l'arrête pas


if __name__ == "__main__":
    main()