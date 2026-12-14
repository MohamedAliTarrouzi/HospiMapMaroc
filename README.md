# HospiMapMaroc

HospiMapMaroc est un projet de **Big Data** destiné à analyser la couverture hospitalière du Maroc à partir du jeu de données « Liste des hôpitaux 2025 » publié sur *data.gov.ma*. Le projet combine la collecte de données, Apache Spark, Spark SQL, Spark Structured Streaming, Spark MLlib, Python et une application Streamlit.

Son objectif est de transformer les données publiques en informations utiles pour :

- cartographier les établissements par région et par province ;
- analyser la répartition des niveaux de soins et des spécialités ;
- mesurer la diversité de la couverture hospitalière ;
- comparer plusieurs méthodes de clustering ;
- identifier les provinces faiblement dotées et les provinces prioritaires ;
- démontrer une ingestion en temps réel à partir de fichiers déposés en continu.

---

## 1. Résumé du jeu de données

### Source

- **Portail** : data.gov.ma
- **Fichier** : `liste-des-hopitaux-2025.xlsx`
- **Feuille Excel** : `Hopitaux_2025`
- **Date de collecte enregistrée** : 12 décembre 2026
- **Format brut** : Microsoft Excel, puis conversion au format CSV
- **Format analytique** : CSV brut et tables Parquet produites par Spark

> Le champ `SOURCE_URL` contient actuellement un lien générique à compléter avec l’adresse exacte de la fiche du jeu de données sur data.gov.ma.

### Dimensions

Les données sources contiennent :

| Élément | Nombre |
|---|---:|
| Lignes / établissements | 184 |
| Régions | 12 |
| Provinces ou préfectures | 79 |
| Communes | 136 |
| Établissements distincts | 155 |
| Catégories hospitalières | 8 |
| Valeurs manquantes | 0 |
| Doublons complets | 0 |

La structure du fichier contient cinq colonnes :

| Colonne source | Colonne Spark/Python |
|---|---|
| Région | `region` |
| Province/Délégation | `province` |
| Commune | `commune` |
| Etablissement hospitalier | `etablissement` |
| Catégorie | `categorie` |

### Répartition des catégories

| Code | Libellé | Nombre |
|---|---|---:|
| HP | Hôpital provincial | 76 |
| HPr | Hôpital de proximité | 45 |
| HIR | Hôpital interrégional / universitaire | 28 |
| HR | Hôpital régional | 18 |
| CPU | Centre psychiatrique universitaire | 6 |
| CRO | Centre régional d’oncologie | 5 |
| HPsyP | Hôpital psychiatrique provincial | 4 |
| HPsyR | Hôpital psychiatrique régional | 2 |

L’ensemble comprend donc principalement des hôpitaux provinciaux et de proximité. Les structures spécialisées, notamment l’oncologie et la psychiatrie, sont beaucoup moins nombreuses.

### Qualité des données

- aucune valeur manquante dans les cinq colonnes principales ;
- aucun doublon complet dans le fichier source ;
- normalisation des espaces avant et après les valeurs textuelles ;
- harmonisation des termes `Mohamed`/`Mohammed` et `Vi`/`VI` ;
- suppression des suffixes `(Mun.)` et `(Arrond.)` pour obtenir le nom de commune ;
- conservation de l’information administrative originale dans `type_commune` : Municipalité, Arrondissement ou Commune rurale ;
- suppression des lignes de région ou de catégorie nulles ;
- dédoublonnage des établissements après transformation.

---

## 2. Architecture du projet

```text
liste-des-hopitaux-2025.xlsx
            │
            ▼
[Collecte pandas]
  src/collecte.py
            │
            ▼
data/raw/hopitaux_2025.csv
            │
            ├──────────────────────────────────────┐
            ▼                                      ▼
[Prétraitement Spark SQL]                 [Ingestion temps réel]
src/preprocessing_sql.py                  src/producteur_flux.py
            │                                      │
            ▼                                      ▼
data/output/hopitaux_clean             data/stream/*.csv
            │                                      │
            ├──────────────┐                         ▼
            ▼              ▼               [Structured Streaming]
[Variables provinciales] [Analyses SQL]    src/streaming.py
src/ml_features.py                       │
            │                            ├── stream_agg
            ▼                            └── stream_progress
[data/output/features_province]
            │
            ▼
[Comparaison MLlib]
src/ml_comparaison.py
            │
            ├── comparaison_modeles
            ├── meilleurs_modeles
            ├── provinces_clusters
            ├── profils_clusters
            └── modele_retenu.json
            │
            ▼
[Dashboard Streamlit]
src/streamlit_app.py
```

### Organisation des dossiers

```text
projet_PBD/
├── src/
│   ├── collecte.py                 # conversion Excel vers CSV
│   ├── preprocessing_sql.py        # nettoyage et requêtes Spark SQL
│   ├── ml_features.py              # construction du jeu de variables provincial
│   ├── ml_comparaison.py           # entraînement et comparaison des modèles
│   ├── spark_session.py            # configuration commune de Spark
│   ├── config.py                   # chemins, colonnes et environnement Windows
│   ├── verif_spark.py              # vérification Java/Spark/CSV
│   ├── producteur_flux.py          # simulation de l’envoi temps réel
│   ├── streaming.py                # Spark Structured Streaming
│   └── streamlit_app.py            # interface utilisateur
├── data/
│   ├── raw/                        # données brutes et métadonnées
│   ├── stream/                     # micro-lots CSV déposés par le producteur
│   └── output/                     # tables Parquet, graphiques et choix du modèle
├── hadoop/                         # dépendances Windows et winutils.exe
├── notebooks/                      # travaux exploratoires éventuels
├── rapport/                       # rapports du projet
├── requirements.txt
└── README.md
```

Les principales technologies sont :

- **Python** pour l’orchestration ;
- **pandas/openpyxl** pour la collecte et la conversion Excel ;
- **Apache Spark** en mode `local[*]` ;
- **Spark SQL** pour les transformations et agrégations ;
- **Spark Structured Streaming** pour le traitement de micro-lots ;
- **Spark MLlib** pour le clustering ;
- **scikit-learn** pour le calcul de l’ARI ;
- **Matplotlib** pour les graphiques ;
- **Streamlit** pour le tableau de bord ;
- **Parquet** pour le stockage analytique persistant.

---

## 3. Pipeline Spark

### Étape 1 — Collecte

Le script `src/collecte.py` :

1. ouvre `liste-des-hopitaux-2025.xlsx` ;
2. lit la feuille `Hopitaux_2025` ;
3. vérifie la présence des cinq colonnes attendues ;
4. vérifie les valeurs manquantes et les doublons ;
5. renomme les colonnes avec des identifiants simples ;
6. écrit `data/raw/hopitaux_2025.csv` en UTF-8 ;
7. crée `data/raw/metadata_collecte.json` pour garder la traçabilité.

Commande :

```powershell
python src/collecte.py
```

### Étape 2 — Prétraitement Spark SQL

Le script `src/preprocessing_sql.py` lit le CSV avec un schéma Spark explicite, puis crée la table `hopitaux_clean`.

Les transformations principales sont :

- suppression des espaces autour des chaînes ;
- suppression des doublons ;
- suppression des suffixes entre parenthèses dans les communes ;
- attribution d’un type de commune ;
- ajout du libellé complet de chaque catégorie ;
- ajout du niveau de soins : Local, Provincial, Régional ou Spécialisé.

Les agrégations produites comprennent :

- `par_region` : nombre d’hôpitaux, provinces et catégories par région ;
- `par_categorie` : effectif et pourcentage de chaque catégorie ;
- `region_niveau` : tableau croisé région/niveau de soins ;
- `par_province` : profil global de chaque province ;
- `provinces_un_seul_hopital` : provinces ayant un seul établissement ;
- `specialites_par_region` : oncologie, psychiatrie et structures universitaires par région.

Commande :

```powershell
python src/preprocessing_sql.py
```

### Étape 3 — Flux Spark Structured Streaming

Le streaming simule une arrivée progressive des données sans attendre un seul fichier complet.

1. `producteur_flux.py` découpe le CSV par région.
2. Chaque lot est écrit dans `data/stream/lot_XX.csv`.
3. `streaming.py` surveille ce dossier avec Spark Structured Streaming.
4. Les micro-batchs sont traités toutes les cinq secondes.
5. Les résultats sont cumulés par région et catégorie.
6. `foreachBatch` écrit les agrégats dans `stream_agg` et l’historique dans `stream_progress`.

Exemple de lancement dans deux terminaux :

```powershell
python src/streaming.py --duree 180
```

```powershell
python src/producteur_flux.py --pause 10
```

Le checkpoint `data/output/_checkpoint_stream` permet à Spark de conserver son état. Pour repartir d’un flux propre, les sorties, le journal de progression et le checkpoint sont supprimés au démarrage du consommateur.

### Étape 4 — Construction des variables

Le script `src/ml_features.py` construit une ligne par province à partir de la table `hopitaux_clean`.

#### Variables complètes

Le jeu complet contient 11 variables :

- nombre d’hôpitaux de catégorie HPr ;
- nombre d’hôpitaux de catégorie HP ;
- nombre d’hôpitaux de catégorie HR ;
- nombre d’hôpitaux de catégorie HIR ;
- nombre d’hôpitaux de catégorie CRO ;
- nombre d’hôpitaux de catégorie CPU ;
- nombre d’hôpitaux de catégorie HPsyP ;
- nombre d’hôpitaux de catégorie HPsyR ;
- nombre total d’hôpitaux ;
- nombre de catégories représentées ;
- nombre de communes contenant au moins un hôpital.

#### Variables réduites

Le jeu réduit contient cinq variables plus lisibles :

- `total` : nombre total d’hôpitaux ;
- `nb_categories` : diversité des catégories ;
- `niveau_regional` : HR + HIR ;
- `niveau_local` : HP + HPr ;
- `specialites` : CRO + CPU + HPsyP + HPsyR.

Les variables sont converties en nombres doubles puis standardisées pour les modèles. Une ACP à trois composantes est également calculée sur le jeu réduit.

Commande :

```powershell
python src/ml_features.py
```

---

## 4. Architecture du modèle de clustering

Le projet compare trois algorithmes issus de **Spark MLlib** :

- **KMeans** : partitionnement en k centroïdes, adapté aux profils sphériques ;
- **BisectingKMeans** : KMeans bisectif hiérarchique descendant ;
- **GaussianMixture** : mélange de distributions gaussiennes, avec probabilités d’appartenance.

Les configurations testées utilisent :

- trois jeux de variables : complet, réduit, réduit avec ACP ;
- `k` allant de 2 à 6 ;
- une graine principale fixe de 42 ;
- cinq graines supplémentaires pour l’étude de stabilité : 1, 7, 42, 123 et 2026.

### Métriques

| Métrique | Interprétation |
|---|---|
| Silhouette | Mesure la cohésion et la séparation des groupes. Plus elle est proche de 1, mieux c’est. |
| Davies-Bouldin | Mesure la compactité et la séparation des groupes. Plus la valeur est faible, mieux c’est. |
| ARI | Mesure la stabilité des partitions obtenues avec plusieurs graines. Plus elle est proche de 1, mieux c’est. |
| Taille minimale | Vérifie qu’aucun groupe ne contient une seule province. |
| Log-vraisemblance | Mesure propre à GaussianMixture ; une valeur plus élevée indique un meilleur ajustement probabiliste. |

La sélection impose :

- au moins trois groupes ;
- ARI supérieur ou égal à 0,70 ;
- chaque groupe contient au moins deux provinces ;
- dans ces limites, choix du score de silhouette maximal.

---

## 5. Comparaison des modèles

Les meilleures configurations calculées par le projet sont les suivantes :

| Modèle | Variables | k | Silhouette | Davies-Bouldin | ARI | Plus petit groupe | Éligible |
|---|---|---:|---:|---:|---:|---:|---|
| KMeans | ACP du jeu réduit | 6 | **0,8073** | **0,5966** | **0,8786** | 2 provinces | Oui |
| BisectingKMeans | ACP du jeu réduit | 6 | 0,6509 | 1,0619 | 0,7698 | 2 provinces | Oui |
| GaussianMixture | ACP du jeu réduit | 5 | 0,6502 | 1,0967 | 0,5658 | 2 provinces | Non |

### Analyse des résultats

- **KMeans** obtient la meilleure silhouette, le meilleur indice de Davies-Bouldin et la meilleure stabilité. C’est donc le modèle retenu.
- **BisectingKMeans** reste éligible et relativement stable, mais sépare les provinces avec une qualité nettement inférieure à celle de KMeans.
- **GaussianMixture** produit une partition cohérente, mais son ARI de 0,5658 est inférieur au seuil fixé à 0,70. Il n’est donc pas retenu pour des raisons de stabilité.
- Les trois meilleurs résultats utilisent l’ACP du jeu réduit, ce qui confirme que cette représentation simplifiée conserve l’essentiel des différences entre provinces.

### Modèle retenu

```text
KMeans
Jeu de variables : réduit + ACP à 3 composantes
Nombre de groupes : 6
Silhouette : 0,8073
Davies-Bouldin : 0,5966
ARI : 0,8786
Plus petit groupe : 2 provinces
```

Ce choix est enregistré dans `data/output/modele_retenu.json`.

### Profils issus du modèle retenu

| Groupe | Profil | Nombre moyen d’hôpitaux | Nombre moyen de catégories | Provinces |
|---:|---|---:|---:|---:|
| 2 | Pôle hospitalier | 8,67 | 4,67 | 3 |
| 4 | Couverture intermédiaire 1 | 6,00 | 2,50 | 4 |
| 3 | Couverture intermédiaire 2 | 5,00 | 2,50 | 2 |
| 5 | Couverture intermédiaire 3 | 2,86 | 2,43 | 7 |
| 0 | Couverture intermédiaire 4 | 2,29 | 1,90 | 31 |
| 1 | Couverture minimale | 1,03 | 1,03 | 32 |

Au total, **32 provinces** sont classées prioritaires avec une couverture minimale. Les trois provinces les mieux dotées constituent le groupe « Pôle hospitalier ». Les profils intermédiaires permettent de distinguer les situations selon le nombre d’hôpitaux, la diversité des catégories et la présence de structures régionales ou spécialisées.

### Interprétation limitée

Le clustering décrit la structure observée dans les données ; il ne mesure pas directement la demande sanitaire réelle, la population, la distance géographique ou les capacités d’accueil. Ces variables devraient être intégrées pour améliorer une décision sanitaire opérationnelle.

---

## 6. Application Streamlit

L’application propose cinq vues :

1. **Vue d’ensemble** : indicateurs, graphiques régionaux et liste des établissements ;
2. **Flux temps réel** : progression des micro-batchs et agrégat région/catégorie ;
3. **Analyses Spark SQL** : catégories, niveaux de soins, spécialités et provinces isolées ;
4. **Comparaison des modèles** : meilleurs résultats, silhouette, ACP et toutes les configurations ;
5. **Profils des provinces** : clusters, profils moyens, provinces prioritaires et désaccords entre modèles.

Commande de lancement :

```powershell
streamlit run src/streamlit_app.py
```

---

## 7. Installation sous Windows

### Prérequis

- Python 3.11 ou 3.12 recommandé pour cette stack ;
- Java JDK 17 ;
- environnement virtuel Python ;
- Apache Spark installé via le paquet PySpark ;
- pour Windows, Hadoop configuré avec `winutils.exe` dans `hadoop/bin`.

### Création de l’environnement

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Configuration de Java

Exemple sous Windows :

```powershell
setx JAVA_HOME "C:\Program Files\Eclipse Adoptium\jdk-17.0.13.11-hotspot"
setx HADOOP_HOME "C:\Users\PRIMERO\Desktop\P_Big_data\projet_PBD\hadoop"
```

Fermer puis rouvrir VS Code/PowerShell après cette modification.

Le script `config.py` tente également de détecter les JDK installés dans les emplacements Windows usuels et ajoute automatiquement le dossier Hadoop du projet au `PATH` si `winutils.exe` existe.

---

## 8. Exécution complète

Depuis la racine de `projet_PBD` :

```powershell
python src/verif_spark.py
python src/collecte.py
python src/preprocessing_sql.py
python src/ml_features.py
python src/ml_comparaison.py
streamlit run src/streamlit_app.py
```

Pour tester le streaming, lancer d’abord le consommateur puis le producteur :

```powershell
python src/streaming.py --duree 180
```

Dans un deuxième terminal :

```powershell
python src/producteur_flux.py --pause 10
```

Puis actualiser la page « Flux temps réel » dans Streamlit.

---

## 9. Résultats persistants

Les sorties principales sont :

| Chemin | Contenu |
|---|---|
| `data/raw/hopitaux_2025.csv` | données collectées au format CSV |
| `data/raw/metadata_collecte.json` | métadonnées de collecte |
| `data/output/hopitaux_clean` | données nettoyées et enrichies |
| `data/output/par_region` | agrégats par région |
| `data/output/par_categorie` | répartition nationale des catégories |
| `data/output/specialites_par_region` | couverture des spécialités |
| `data/output/features_province` | jeu de variables utilisé pour le clustering |
| `data/output/comparaison_modeles` | toutes les configurations testées |
| `data/output/meilleurs_modeles` | meilleure configuration de chaque modèle |
| `data/output/provinces_clusters` | affectation des 79 provinces aux groupes |
| `data/output/profils_clusters` | moyennes de chaque profil |
| `data/output/figures` | graphiques de silhouette et ACP |
| `data/output/modele_retenu.json` | modèle final et justification |
| `data/output/stream_agg` | agrégat temps réel courant |
| `data/output/stream_progress` | progression des micro-batchs |

---

## 10. Axes d’amélioration

- compléter le lien officiel exact du jeu de données ;
- ajouter la population des provinces pour calculer des indicateurs par habitant ;
- ajouter la distance aux établissements et les temps d’accès ;
- intégrer les capacités d’hospitalisation et les effectifs médicaux ;
- vérifier les données géographiques pour une cartographie interactive ;
- tester des validations croisées supplémentaires des clusters ;
- adapter le streaming à une source Kafka ou à des fichiers enregistrés dans un stockage distribué ;
- augmenter la fenêtre temporelle afin de suivre l’évolution des infrastructures ;
- automatiser la collecte, les tests et la génération du rapport.
