"""Étape 4b - Étude comparative de 3 modèles de clustering (Spark MLlib).

Modèles   : KMeans, BisectingKMeans, GaussianMixture
Variables : 3 jeux (complet, réduit, réduit + ACP)
k testés  : 2 à 6
Critères  : silhouette (MLlib), Davies-Bouldin, stabilité (ARI sur 5 seeds),
            taille du plus petit groupe

Entrée  : data/output/features_province   (produit par ml_features.py)
Sorties : data/output/comparaison_modeles     tableau de toutes les configurations
          data/output/meilleurs_modeles       meilleure configuration de chaque modèle
          data/output/provinces_clusters      provinces + clusters + profils
          data/output/profils_clusters        profil moyen de chaque groupe
          data/output/figures/*.png           graphiques
          data/output/modele_retenu.json      choix final et justification

Lancement :
    python src/ml_comparaison.py
"""
import json

import matplotlib
matplotlib.use("Agg")  # pas de fenêtre : on enregistre les images
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.clustering import BisectingKMeans, GaussianMixture, KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import PCA, StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from sklearn.metrics import adjusted_rand_score

from config import OUTPUT_DIR, SUR_DATABRICKS
from ml_features import FEATURES_COMPLETES, FEATURES_REDUITES
from spark_session import get_spark

K_VALUES = range(2, 7)
SEEDS = [1, 7, 42, 123, 2026]
SEED = 42

# Règles de choix du modèle final
K_MIN_DECISION = 3     # au moins 3 profils pour être utile à la décision
ARI_MIN = 0.70         # le modèle doit être assez stable
TAILLE_MIN = 2         # pas de groupe d'une seule province

FIG_DIR = OUTPUT_DIR / "figures"


# ----------------------------------------------------------------------
# Préparation des variables
# ----------------------------------------------------------------------
def preparer_jeux(df):
    """Retourne {nom_du_jeu: DataFrame avec une colonne 'features'}.

    Important : StandardScaler avec withMean=False (on divise par l'écart-type
    sans centrer). Avec des données centrées, la moyenne vaut exactement 0 et
    BisectingKMeans de Spark n'arrive plus à couper le premier groupe en deux
    (il perturbe le centre de façon multiplicative : 0 x (1 ± bruit) = 0).
    Ne pas centrer ne change rien aux distances, donc rien pour KMeans et GMM.
    """
    jeux = {}

    # Jeu complet : 11 variables standardisées
    pipe = Pipeline(stages=[
        VectorAssembler(inputCols=FEATURES_COMPLETES, outputCol="brut"),
        StandardScaler(inputCol="brut", outputCol="features", withMean=False, withStd=True),
    ])
    jeux["complet"] = pipe.fit(df).transform(df)

    # Jeu réduit : 5 variables standardisées
    pipe = Pipeline(stages=[
        VectorAssembler(inputCols=FEATURES_REDUITES, outputCol="brut"),
        StandardScaler(inputCol="brut", outputCol="features", withMean=False, withStd=True),
    ])
    jeux["reduit"] = pipe.fit(df).transform(df)

    # Jeu réduit + ACP à 3 composantes
    pipe = Pipeline(stages=[
        VectorAssembler(inputCols=FEATURES_REDUITES, outputCol="brut"),
        StandardScaler(inputCol="brut", outputCol="scaled", withMean=False, withStd=True),
        PCA(k=3, inputCol="scaled", outputCol="features"),
    ])
    modele_pca = pipe.fit(df)
    variance = modele_pca.stages[-1].explainedVariance.toArray()
    print(f"ACP (jeu réduit) : variance expliquée par 3 composantes = {variance.sum():.1%}")
    jeux["reduit_pca"] = modele_pca.transform(df)

    return jeux


def creer_modele(nom: str, k: int, seed: int):
    if nom == "KMeans":
        return KMeans(k=k, seed=seed, maxIter=50, featuresCol="features")
    if nom == "BisectingKMeans":
        return BisectingKMeans(k=k, seed=seed, maxIter=50, featuresCol="features")
    if nom == "GaussianMixture":
        return GaussianMixture(k=k, seed=seed, maxIter=200, tol=1e-4, featuresCol="features")
    raise ValueError(nom)


# ----------------------------------------------------------------------
# Métriques
# ----------------------------------------------------------------------
def davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """Indice de Davies-Bouldin (plus bas = meilleur). Absent de MLlib."""
    groupes = np.unique(labels)
    if len(groupes) < 2:
        return float("nan")
    centres = np.array([X[labels == g].mean(axis=0) for g in groupes])
    dispersions = np.array([
        np.linalg.norm(X[labels == g] - centres[i], axis=1).mean()
        for i, g in enumerate(groupes)
    ])
    db = []
    for i in range(len(groupes)):
        ratios = [
            (dispersions[i] + dispersions[j]) / np.linalg.norm(centres[i] - centres[j])
            for j in range(len(groupes)) if j != i
        ]
        db.append(max(ratios))
    return float(np.mean(db))


def vers_pandas(pred_df) -> pd.DataFrame:
    """Récupère province, features (numpy) et prediction dans pandas (79 lignes)."""
    pdf = (
        pred_df.select("province", vector_to_array("features").alias("x"), "prediction")
        .toPandas()
    )
    return pdf


def silhouette(pred) -> float:
    # créé ici (et pas au chargement du module) car il faut que Spark soit démarré
    evaluateur = ClusteringEvaluator(featuresCol="features", predictionCol="prediction",
                                     metricName="silhouette", distanceMeasure="squaredEuclidean")
    return float(evaluateur.evaluate(pred))


def evaluer(nom_modele: str, jeu: str, data, k: int) -> dict:
    """Entraîne un modèle et calcule silhouette, Davies-Bouldin, tailles."""
    res = {"modele": nom_modele, "jeu_variables": jeu, "k": k}
    try:
        modele = creer_modele(nom_modele, k, SEED).fit(data)
        pred = modele.transform(data)
        pdf = vers_pandas(pred)
        X = np.vstack(pdf["x"].values)
        labels = pdf["prediction"].values
        tailles = pd.Series(labels).value_counts()

        res["nb_groupes_obtenus"] = int(len(tailles))
        res["silhouette"] = silhouette(pred) if len(tailles) > 1 else float("nan")
        res["davies_bouldin"] = davies_bouldin(X, labels)
        res["taille_min"] = int(tailles.min())
        res["taille_max"] = int(tailles.max())
        if nom_modele == "GaussianMixture":
            res["log_vraisemblance"] = float(modele.summary.logLikelihood)
        res["statut"] = "ok"
    except Exception as e:  # GMM peut échouer avec peu de données
        res["statut"] = f"échec : {type(e).__name__}"
    return res


def stabilite(nom_modele: str, data, k: int) -> float:
    """ARI moyen entre les partitions obtenues avec 5 seeds différents."""
    partitions = []
    for s in SEEDS:
        try:
            pred = creer_modele(nom_modele, k, s).fit(data).transform(data)
            partitions.append(pred.select("prediction").toPandas()["prediction"].values)
        except Exception:
            pass
    if len(partitions) < 2:
        return float("nan")
    scores = [adjusted_rand_score(partitions[i], partitions[j])
              for i in range(len(partitions)) for j in range(i + 1, len(partitions))]
    return float(np.mean(scores))


# ----------------------------------------------------------------------
# Programme principal
# ----------------------------------------------------------------------
def main() -> None:
    spark = get_spark("HospiMap - comparaison des modeles")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = spark.read.parquet(str(OUTPUT_DIR / "features_province"))
    jeux = preparer_jeux(df)
    modeles = ["KMeans", "BisectingKMeans", "GaussianMixture"]

    # 1. Toutes les configurations : modèle × jeu de variables × k
    lignes = []
    for jeu, data in jeux.items():
        for nom in modeles:
            for k in K_VALUES:
                r = evaluer(nom, jeu, data, k)
                lignes.append(r)
                print(f"{nom:16s} | {jeu:10s} | k={k} | "
                      f"silhouette={r.get('silhouette', float('nan')):.3f} | "
                      f"DB={r.get('davies_bouldin', float('nan')):.3f} | {r['statut']}")
    resultats = pd.DataFrame(lignes)

    # 2. Stabilité (ARI) pour la meilleure valeur de k (>= K_MIN_DECISION)
    #    de chaque couple modèle × jeu de variables
    resultats["stabilite_ari"] = np.nan
    valides = resultats[(resultats["statut"] == "ok") & (resultats["k"] >= K_MIN_DECISION)]
    for (nom, jeu), grp in valides.groupby(["modele", "jeu_variables"]):
        idx = grp["silhouette"].idxmax()
        k = int(resultats.loc[idx, "k"])
        resultats.loc[idx, "stabilite_ari"] = stabilite(nom, jeux[jeu], k)
        print(f"Stabilité {nom} / {jeu} / k={k} : ARI = {resultats.loc[idx, 'stabilite_ari']:.3f}")

    # 3. Meilleure configuration de chaque modèle
    candidats = resultats[resultats["stabilite_ari"].notna()].copy()
    candidats["eligible"] = (
        (candidats["stabilite_ari"] >= ARI_MIN) & (candidats["taille_min"] >= TAILLE_MIN)
    )
    meilleurs = (
        candidats.sort_values(["eligible", "silhouette"], ascending=False)
        .groupby("modele").head(1)
        .sort_values("silhouette", ascending=False)
        .reset_index(drop=True)
    )

    # 4. Modèle retenu : le meilleur éligible (sinon le meilleur tout court)
    choix = meilleurs.iloc[0]
    justification = (
        f"{choix['modele']} sur le jeu '{choix['jeu_variables']}' avec k={int(choix['k'])} : "
        f"silhouette={choix['silhouette']:.3f}, Davies-Bouldin={choix['davies_bouldin']:.3f}, "
        f"stabilité ARI={choix['stabilite_ari']:.3f}, plus petit groupe={int(choix['taille_min'])} provinces. "
        f"Règles : k >= {K_MIN_DECISION}, ARI >= {ARI_MIN}, taille min >= {TAILLE_MIN}, "
        f"puis silhouette maximale."
    )
    if not bool(choix["eligible"]):
        justification += " Attention : aucun modèle ne respecte toutes les règles."
    print("\nMODÈLE RETENU :", justification)

    # 5. Partitions finales des 3 modèles (meilleure config de chacun)
    provinces = df.select("region", "province", *FEATURES_REDUITES).toPandas()
    for _, m in meilleurs.iterrows():
        data = jeux[m["jeu_variables"]]
        modele = creer_modele(m["modele"], int(m["k"]), SEED).fit(data)
        pred = modele.transform(data)
        cols = ["province", "prediction"]
        if m["modele"] == "GaussianMixture":
            # probabilité du groupe le plus probable (certitude de l'affectation)
            pred = pred.withColumn("proba_max", F.array_max(vector_to_array("probability")))
            cols.append("proba_max")
        p = pred.select(*cols).toPandas().rename(columns={"prediction": f"cluster_{m['modele']}"})
        if "proba_max" in p:
            p = p.rename(columns={"proba_max": "gmm_proba_max"})
        provinces = provinces.merge(p, on="province")

    # 6. Noms des profils pour le modèle retenu (classés par nombre moyen d'hôpitaux)
    col_choix = f"cluster_{choix['modele']}"
    ordre = provinces.groupby(col_choix)["total"].mean().sort_values(ascending=False).index
    k_final = len(ordre)
    noms = {}
    for rang, cl in enumerate(ordre):
        if rang == 0:
            noms[cl] = "Pôle hospitalier"
        elif rang == k_final - 1:
            noms[cl] = "Couverture minimale"
        else:
            noms[cl] = f"Couverture intermédiaire {rang}" if k_final > 3 else "Couverture intermédiaire"
    provinces["cluster"] = provinces[col_choix]
    provinces["profil"] = provinces[col_choix].map(noms)
    provinces["prioritaire"] = provinces["profil"] == "Couverture minimale"

    # Désaccord entre modèles : signal d'une province « limite »
    cols_clusters = [c for c in provinces.columns if c.startswith("cluster_")]
    # une province est « en désaccord » si ses voisins de groupe ne sont pas
    # les mêmes d'un modèle à l'autre
    voisins = []
    for _, row in provinces.iterrows():
        ensembles = []
        for c in cols_clusters:
            ensembles.append(frozenset(provinces.loc[provinces[c] == row[c], "province"]))
        voisins.append(len(set(ensembles)) > 1)
    provinces["desaccord_modeles"] = voisins

    profils = (
        provinces.groupby(["cluster", "profil"])[FEATURES_REDUITES].mean().round(2)
        .join(provinces.groupby(["cluster", "profil"]).size().rename("nb_provinces"))
        .reset_index()
        .sort_values("total", ascending=False)
    )

    # 7. Sauvegardes (via Spark, en Parquet)
    def sauver(pdf: pd.DataFrame, nom: str) -> None:
        spark.createDataFrame(pdf).write.mode("overwrite").parquet(str(OUTPUT_DIR / nom))

    sauver(resultats.drop(columns=[c for c in resultats if resultats[c].isna().all()]),
           "comparaison_modeles")
    sauver(meilleurs.drop(columns=["eligible"]).assign(eligible=meilleurs["eligible"].astype(bool)),
           "meilleurs_modeles")
    sauver(provinces, "provinces_clusters")
    sauver(profils, "profils_clusters")
    (OUTPUT_DIR / "modele_retenu.json").write_text(json.dumps({
        "modele": choix["modele"],
        "jeu_variables": choix["jeu_variables"],
        "k": int(choix["k"]),
        "silhouette": round(float(choix["silhouette"]), 4),
        "davies_bouldin": round(float(choix["davies_bouldin"]), 4),
        "stabilite_ari": round(float(choix["stabilite_ari"]), 4),
        "justification": justification,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # 8. Graphiques
    # 8a. Silhouette selon k, un graphique par jeu de variables
    fig, axes = plt.subplots(1, len(jeux), figsize=(15, 4), sharey=True)
    for ax, jeu in zip(axes, jeux):
        for nom in modeles:
            d = resultats[(resultats["jeu_variables"] == jeu) & (resultats["modele"] == nom)]
            ax.plot(d["k"], d["silhouette"], marker="o", label=nom)
        ax.set_title(f"Jeu de variables : {jeu}")
        ax.set_xlabel("k (nombre de groupes)")
        ax.set_xticks(list(K_VALUES))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Score de silhouette")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "silhouette_par_k.png", dpi=120)
    plt.close(fig)

    # 8b. Projection ACP 2D colorée par cluster, pour chaque modèle
    pca2 = Pipeline(stages=[
        VectorAssembler(inputCols=FEATURES_REDUITES, outputCol="brut"),
        StandardScaler(inputCol="brut", outputCol="scaled", withMean=False, withStd=True),
        PCA(k=2, inputCol="scaled", outputCol="pc"),
    ]).fit(df).transform(df)
    coords = pca2.select("province", vector_to_array("pc").alias("pc")).toPandas()
    coords["pc1"] = coords["pc"].str[0]
    coords["pc2"] = coords["pc"].str[1]
    coords = coords.drop(columns="pc").merge(provinces, on="province")
    # petit décalage aléatoire : beaucoup de provinces ont exactement le même profil
    rng = np.random.default_rng(0)
    jitter = rng.normal(0, 0.05, size=(len(coords), 2))

    fig, axes = plt.subplots(1, len(cols_clusters), figsize=(15, 4.5))
    for ax, c in zip(axes, cols_clusters):
        ax.scatter(coords["pc1"] + jitter[:, 0], coords["pc2"] + jitter[:, 1],
                   c=coords[c], cmap="tab10", s=40, alpha=0.8)
        ax.set_title(c.replace("cluster_", ""))
        ax.set_xlabel("Composante 1")
        ax.set_ylabel("Composante 2")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "acp_clusters.png", dpi=120)
    plt.close(fig)

    # Résumé terminal
    print("\nMeilleure configuration de chaque modèle :")
    print(meilleurs[["modele", "jeu_variables", "k", "silhouette", "davies_bouldin",
                     "stabilite_ari", "taille_min", "eligible"]].to_string(index=False))
    print("\nProfils du modèle retenu :")
    print(profils.to_string(index=False))
    print(f"\nGraphiques : {FIG_DIR}")

    if not SUR_DATABRICKS:
        spark.stop()   # sur Databricks, la session est partagée : on ne l'arrête pas


if __name__ == "__main__":
    main()