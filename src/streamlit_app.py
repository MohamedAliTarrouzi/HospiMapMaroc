import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "output"
SRC = ROOT / "src"

st.set_page_config(page_title="HospiMap Maroc", layout="wide")


# ----------------------------------------------------------------------
# Lecture des résultats Spark
# ----------------------------------------------------------------------
@st.cache_data
def lire(nom: str) -> pd.DataFrame:
    chemin = OUTPUT / nom
    if not chemin.exists():
        return pd.DataFrame()
    return pd.read_parquet(chemin)


def lire_sans_cache(nom: str) -> pd.DataFrame:
    """Pour le flux temps réel : on veut toujours la dernière version."""
    chemin = OUTPUT / nom
    if not chemin.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(chemin)
    except Exception:  # fichier en cours d'écriture par Spark
        return pd.DataFrame()


def lancer_job(script: str) -> tuple[bool, str]:
    res = subprocess.run([sys.executable, str(SRC / script)], cwd=ROOT,
                         capture_output=True, text=True)
    return res.returncode == 0, (res.stdout + res.stderr)[-3000:]


# ----------------------------------------------------------------------
# Barre latérale
# ----------------------------------------------------------------------
st.sidebar.title("🏥 HospiMap Maroc")
st.sidebar.caption("Couverture hospitalière et typologie des provinces — backend Apache Spark")
page = st.sidebar.radio("Navigation", [
    "Vue d'ensemble",
    "Flux temps réel",
    "Analyses Spark SQL",
    "Comparaison des modèles",
    "Profils des provinces",
])

st.sidebar.divider()
st.sidebar.subheader("Backend Spark")
if st.sidebar.button("Relancer l'analyse (SQL + ML)"):
    for script in ["preprocessing_sql.py", "ml_features.py", "ml_comparaison.py"]:
        with st.spinner(f"Spark exécute {script}..."):
            ok, log = lancer_job(script)
        if not ok:
            st.sidebar.error(f"Échec de {script}")
            st.sidebar.code(log)
            break
    else:
        st.cache_data.clear()
        st.sidebar.success("Analyse terminée")

clean = lire("hopitaux_clean")
if clean.empty:
    st.warning("Aucun résultat trouvé. Lance d'abord : "
               "`python src/collecte.py` puis `python src/preprocessing_sql.py`.")
    st.stop()

regions = sorted(clean["region"].unique())
filtre = st.sidebar.multiselect("Filtrer par région", regions)


def filtrer(df: pd.DataFrame) -> pd.DataFrame:
    if filtre and "region" in df.columns:
        return df[df["region"].isin(filtre)]
    return df


# ----------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------
if page == "Vue d'ensemble":
    st.title("Vue d'ensemble")
    d = filtrer(clean)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hôpitaux", len(d))
    c2.metric("Régions", d["region"].nunique())
    c3.metric("Provinces", d["province"].nunique())
    c4.metric("Catégories", d["categorie"].nunique())

    col_g, col_d = st.columns(2)
    with col_g:
        st.subheader("Hôpitaux par région")
        st.bar_chart(d.groupby("region").size().sort_values(ascending=False))
    with col_d:
        st.subheader("Hôpitaux par niveau de soin")
        st.bar_chart(d.groupby("niveau_soin").size().sort_values(ascending=False))

    st.subheader("Liste des établissements")
    st.dataframe(d[["region", "province", "commune", "type_commune",
                    "etablissement", "categorie_libelle"]],
                 width="stretch", hide_index=True)

elif page == "Flux temps réel":
    st.title("Ingestion en temps réel (Structured Streaming)")
    st.caption("Lance `python src/streaming.py` puis `python src/producteur_flux.py` "
               "dans deux terminaux. La page se met à jour automatiquement.")

    @st.fragment(run_every="3s")   # relit les résultats Spark toutes les 3 secondes
    def afficher_flux():
        progress = lire_sans_cache("stream_progress")
        agg = lire_sans_cache("stream_agg")
        if progress.empty:
            st.info("En attente du premier micro-batch… (streaming.py est-il lancé ?)")
            return

        progress = progress.sort_values("batch_id")
        dernier = progress.iloc[-1]
        c1, c2, c3 = st.columns(3)
        c1.metric("Micro-batchs traités", int(dernier["batch_id"]) + 1)
        c2.metric("Hôpitaux reçus", int(dernier["total_hopitaux"]))
        c3.metric("Régions reçues", f"{int(dernier['nb_regions'])} / 12")

        st.subheader("Hôpitaux reçus au fil des micro-batchs")
        st.line_chart(progress.set_index("batch_id")["total_hopitaux"])

        if not agg.empty:
            st.subheader("Agrégat en continu : région × catégorie")
            tableau = agg.pivot_table(index="region", columns="categorie",
                                      values="nb_hopitaux", fill_value=0)
            st.dataframe(tableau, width="stretch")

    afficher_flux()

elif page == "Analyses Spark SQL":
    st.title("Analyses Spark SQL")

    st.subheader("Répartition des catégories")
    st.dataframe(lire("par_categorie"), width="stretch", hide_index=True)

    st.subheader("Région × niveau de soin")
    st.dataframe(filtrer(lire("region_niveau")), width="stretch", hide_index=True)

    st.subheader("Spécialités par région (oncologie, psychiatrie, universitaire)")
    spec = filtrer(lire("specialites_par_region"))
    st.dataframe(spec, width="stretch", hide_index=True)
    manques = spec[(spec["oncologie"] == 0) | (spec["psychiatrie"] == 0)]
    if not manques.empty:
        st.warning(f"{len(manques)} région(s) sans centre régional d'oncologie "
                   "ou sans structure psychiatrique dédiée.")

    st.subheader("Provinces avec un seul hôpital")
    st.dataframe(filtrer(lire("provinces_un_seul_hopital")),
                 width="stretch", hide_index=True)

elif page == "Comparaison des modèles":
    st.title("Étude comparative : KMeans, BisectingKMeans, GaussianMixture")
    choix_path = OUTPUT / "modele_retenu.json"
    if not choix_path.exists():
        st.info("Lance `python src/ml_comparaison.py` pour générer la comparaison.")
        st.stop()
    choix = json.loads(choix_path.read_text(encoding="utf-8"))
    st.success(f"**Modèle retenu :** {choix['justification']}")

    st.subheader("Meilleure configuration de chaque modèle")
    st.dataframe(lire("meilleurs_modeles").round(3), width="stretch", hide_index=True)

    st.subheader("Score de silhouette selon k")
    st.image(str(OUTPUT / "figures" / "silhouette_par_k.png"))

    st.subheader("Projection ACP des provinces, colorée par cluster")
    st.image(str(OUTPUT / "figures" / "acp_clusters.png"))

    with st.expander("Toutes les configurations testées"):
        st.dataframe(lire("comparaison_modeles").round(3),
                     width="stretch", hide_index=True)

elif page == "Profils des provinces":
    st.title("Profils des provinces et priorités")
    prov = filtrer(lire("provinces_clusters"))
    if prov.empty:
        st.info("Lance `python src/ml_comparaison.py` pour générer les profils.")
        st.stop()

    st.subheader("Profil moyen de chaque groupe")
    st.dataframe(lire("profils_clusters"), width="stretch", hide_index=True)

    st.subheader("Provinces prioritaires (couverture minimale)")
    prio = prov[prov["prioritaire"]].sort_values(["region", "province"])
    st.metric("Provinces prioritaires", len(prio))
    st.dataframe(prio[["region", "province", "total", "nb_categories"]],
                 width="stretch", hide_index=True)

    st.subheader("Provinces « limites » (classées différemment selon le modèle)")
    st.dataframe(prov[prov["desaccord_modeles"]][["region", "province", "profil"]],
                 width="stretch", hide_index=True)

    st.subheader("Toutes les provinces")
    st.dataframe(prov.drop(columns=["prioritaire", "desaccord_modeles"]),
                 width="stretch", hide_index=True)