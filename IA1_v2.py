import warnings
warnings.filterwarnings("ignore")

import io
import time
import textwrap
from datetime import date as _date_mod

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score, davies_bouldin_score

import umap
import hdbscan
import shap

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ──────────────────────────────────────────────────────────────
#  CONFIGURATION PAGE
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Alerte Fournisseurs Maroc",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
#  CSS
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
.header-box {
    background: linear-gradient(135deg, #1F3864, #2E5496);
    padding: 20px 28px; border-radius: 10px; margin-bottom: 20px;
}
.header-box h1 { color: white; font-size: 1.7rem; margin: 0; }
.header-box p  { color: #BDD7EE; font-size: 0.9rem; margin: 4px 0 0; }
.kpi-card {
    border: 1px solid #e0e0e0; border-radius: 8px;
    padding: 16px 10px; text-align: center;
    background: white; box-shadow: 0 2px 6px rgba(0,0,0,.07);
}
.kpi-val { font-size: 2.2rem; font-weight: 700; color: #1F3864; }
.kpi-lab { font-size: 0.8rem; color: #595959; margin-top: 4px; }
.alerte-rouge  { background:#ffcccc; border-left:5px solid #C00000;
                  padding:12px 18px; border-radius:6px; font-weight:700; margin:8px 0; }
.alerte-orange { background:#ffe0b2; border-left:5px solid #C55A11;
                  padding:12px 18px; border-radius:6px; font-weight:700; margin:8px 0; }
.alerte-vert   { background:#ccffcc; border-left:5px solid #375623;
                  padding:12px 18px; border-radius:6px; font-weight:700; margin:8px 0; }
.shap-bar {
    display:inline-block; height:11px; border-radius:3px;
    vertical-align:middle; margin-left:8px;
}
.rapport-ia-bloc {
    background: #FAFCFF;
    border: 1px solid #C5D8F0;
    border-left: 5px solid #2E5496;
    border-radius: 10px;
    padding: 22px 28px;
    margin: 16px 0;
    font-family: 'Georgia', serif;
    font-size: 0.97rem;
    line-height: 1.85;
    color: #1a1a2e;
}
.rapport-ia-titre {
    font-size: 1.08rem;
    font-weight: 700;
    color: #1F3864;
    margin-bottom: 12px;
    border-bottom: 2px solid #BDD7EE;
    padding-bottom: 7px;
    font-family: Arial, sans-serif;
}
.rapport-ia-tag {
    display: inline-block;
    background: #2E5496;
    color: white;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 10px;
    border-radius: 20px;
    margin-right: 6px;
    margin-bottom: 10px;
    letter-spacing: 0.04em;
    font-family: Arial, sans-serif;
}
.rapport-ia-rouge  { border-left-color: #C00000; background: #FFF8F8; }
.rapport-ia-orange { border-left-color: #C55A11; background: #FFFAF5; }
.rapport-ia-vert   { border-left-color: #375623; background: #F5FFF7; }
.synthese-bloc {
    background: #FFFFFF;
    border: 2px solid #1F3864;
    border-radius: 12px;
    padding: 28px 36px;
    margin: 20px 0;
    font-family: 'Georgia', serif;
    font-size: 1.0rem;
    line-height: 2.0;
    color: #0d0d1a;
}
.ia-sep {
    border: none;
    border-top: 1px dashed #BDD7EE;
    margin: 14px 0;
}
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
#  CONSTANTES
# ──────────────────────────────────────────────────────────────
EXCLURE = [
    "ID_Fournisseur", "Nom_Fournisseur", "Secteur", "Region_Maroc",
    "Cluster_Reel", "Note_Risque_Pays", "Certification",
    "Niveau_Alerte", "Priorite_Action", "Score_Risque",
    "Alerte_ML", "Priorite_ML", "Cluster_HDBSCAN",
]
COULEURS = {"🟢 Vert": "#4CAF50", "🟠 Orange": "#FF9800", "🔴 Rouge": "#F44336"}


# ══════════════════════════════════════════════════════════════
#  MOTEUR D'INTERPRÉTATION IA — FONCTIONS NARRATIVES
# ══════════════════════════════════════════════════════════════

def _phrase_pca(n_pca, n_init, pct_var, pct_pc1):
    reduction = (1 - n_pca / n_init) * 100
    txt = (
        f"La PCA a réduit l'espace de représentation de <b>{n_init} dimensions</b> initiales "
        f"à <b>{n_pca} composantes</b> principales, soit une compression de <b>{reduction:.0f}%</b> "
        f"tout en préservant <b>{pct_var:.1f}%</b> de la variance totale du portefeuille. "
    )
    if pct_var >= 95:
        txt += (
            "Cette rétention d'information quasi-intégrale valide la robustesse de la réduction "
            "dimensionnelle : aucune nuance statistiquement significative n'est perdue dans les "
            "étapes ultérieures du pipeline. UMAP et HDBSCAN opèrent donc sur un espace "
            "épuré mais complet, garantissant l'intégrité de l'information fournisseur. "
        )
    else:
        txt += (
            "La variance retenue est inférieure à 95%, suggérant que le dataset contient une "
            "complexité multidimensionnelle élevée. Les composantes écartées peuvent renfermer "
            "des signaux minoritaires pertinents pour certains segments de fournisseurs spécifiques. "
        )
    if pct_pc1 > 40:
        txt += (
            f"La première composante concentre à elle seule <b>{pct_pc1:.1f}%</b> de la variance, "
            "révélant l'existence d'un axe de risque dominant qui structure l'ensemble du "
            "portefeuille fournisseurs. Cet axe mérite une analyse approfondie pour identifier "
            "les variables qui le pilotent et leur signification métier."
        )
    elif pct_pc1 > 20:
        txt += (
            f"La première composante capte <b>{pct_pc1:.1f}%</b> de la variance, traduisant "
            "une structure de risque principale bien définie sans pour autant dominer l'intégralité "
            "du signal. Le risque fournisseur est ainsi partiellement multidimensionnel."
        )
    else:
        txt += (
            f"La première composante n'explique que <b>{pct_pc1:.1f}%</b> de la variance, signe "
            "que le risque fournisseur est fortement multidimensionnel et ne se réduit pas "
            "à un facteur explicatif dominant. Chaque composante apporte une contribution "
            "complémentaire à la compréhension du risque."
        )
    return txt


def _phrase_umap(n_neighbors, min_dist, n_fournisseurs):
    txt = (
        f"La projection UMAP a été calibrée avec <b>n_neighbors={n_neighbors}</b> "
        f"et <b>min_dist={min_dist}</b> sur <b>{n_fournisseurs} fournisseurs</b>. "
    )
    if n_neighbors <= 10:
        txt += (
            "La faible valeur de n_neighbors favorise la détection de micro-structures "
            "et de sous-groupes locaux au sein du portefeuille, au risque de fragmenter "
            "des comportements partageant des similitudes globales. "
        )
    elif n_neighbors <= 20:
        txt += (
            "Le paramètre n_neighbors est bien calibré : il assure un équilibre optimal "
            "entre la préservation des structures locales et la cohérence de la topologie "
            "globale du portefeuille — réglage recommandé pour des datasets de taille intermédiaire. "
        )
    else:
        txt += (
            "La valeur élevée de n_neighbors oriente UMAP vers la capture de structures "
            "globales et de tendances de fond, au détriment de la granularité locale. "
            "Ce choix est adapté aux grands portefeuilles où la vision d'ensemble prime. "
        )
    if min_dist < 0.15:
        txt += (
            "La faible valeur de min_dist génère des clusters visuellement compacts "
            "et bien délimités, facilitant l'identification des groupes à risque "
            "lors de l'exploration visuelle de la projection 2D."
        )
    else:
        txt += (
            "La valeur modérée de min_dist produit une projection plus étalée, "
            "préservant mieux les distances inter-fournisseurs et les nuances "
            "de positionnement relatif entre entités voisines."
        )
    return txt


def _phrase_hdbscan(n_cl, n_br, n_total, sil, dbi):
    txt = (
        f"HDBSCAN a structuré le portefeuille en <b>{n_cl} cluster{'s' if n_cl > 1 else ''}</b> "
        f"cohérents, avec <b>{n_br} fournisseur{'s' if n_br > 1 else ''}</b> "
        f"({n_br/n_total*100:.1f}%) classés comme points de bruit — c'est-à-dire "
        "n'appartenant à aucun groupe suffisamment dense. "
    )
    if n_cl == 1:
        txt += (
            "L'émergence d'un cluster unique révèle une forte homogénéité du portefeuille : "
            "la majorité des fournisseurs partagent un profil de risque similaire. "
            "Les points de bruit représentent alors les seules déviations structurelles notables. "
        )
    elif n_cl <= 3:
        txt += (
            f"La formation de <b>{n_cl} clusters</b> distincts témoigne d'une segmentation "
            "claire en quelques grands profils de risque, facilitant l'allocation des ressources "
            "de surveillance et la définition de stratégies différenciées par groupe. "
        )
    else:
        txt += (
            f"La présence de <b>{n_cl} clusters</b> traduit une forte hétérogénéité du "
            "portefeuille, avec des profils de risque très variés permettant une personnalisation "
            "fine des actions par segment. "
        )
    if n_br / n_total > 0.20:
        txt += (
            f"Le taux de bruit élevé (<b>{n_br/n_total*100:.1f}%</b>) mérite une attention "
            "particulière : ces fournisseurs isolés ne correspondent à aucun profil connu "
            "et constituent a priori les cas les plus atypiques du portefeuille. "
        )
    elif n_br / n_total > 0.10:
        txt += (
            f"Le taux de bruit modéré (<b>{n_br/n_total*100:.1f}%</b>) est normal pour "
            "un portefeuille diversifié. Ces entités méritent une surveillance renforcée. "
        )
    else:
        txt += (
            f"Le faible taux de bruit (<b>{n_br/n_total*100:.1f}%</b>) indique que la "
            "quasi-totalité des fournisseurs s'intègre dans des groupes cohérents, "
            "signe d'une bonne structuration du portefeuille."
        )
    # Métriques de qualité intégrées
    txt += "<hr class='ia-sep'>"
    if sil > 0.70:
        txt += (
            f"Le Silhouette Score de <b>{sil:.3f}</b> est excellent, attestant que les groupes "
            "identifiés sont à la fois denses et bien séparés les uns des autres. "
            "Les affectations de clusters sont hautement fiables. "
        )
    elif sil > 0.50:
        txt += (
            f"Le Silhouette Score de <b>{sil:.3f}</b> est satisfaisant, validant la cohésion "
            "interne des clusters et leur séparation suffisante pour guider les décisions opérationnelles. "
        )
    elif sil > 0.25:
        txt += (
            f"Le Silhouette Score de <b>{sil:.3f}</b> indique une séparation modérée. "
            "Certains fournisseurs se situent à la frontière de plusieurs groupes : "
            "les scores doivent être interprétés avec une prudence renforcée. "
        )
    else:
        txt += (
            f"Le Silhouette Score de <b>{sil:.3f}</b> est faible et signale un chevauchement "
            "significatif entre les clusters. Un ajustement des paramètres est recommandé. "
        )
    txt += "<hr class='ia-sep'>"
    if dbi < 1.0:
        txt += (
            f"L'indice de Davies-Bouldin de <b>{dbi:.3f}</b> est très faible, confirmant "
            "des clusters compacts et bien distants les uns des autres — qualité structurelle élevée. "
        )
    elif dbi < 1.5:
        txt += (
            f"L'indice de Davies-Bouldin de <b>{dbi:.3f}</b> reste en deçà du seuil critique de 1,50, "
            "validant la pertinence du modèle HDBSCAN sur ce portefeuille. "
        )
    elif dbi < 2.5:
        txt += (
            f"L'indice de Davies-Bouldin de <b>{dbi:.3f}</b> dépasse le seuil recommandé de 1,50. "
            "Un recalibrage des hyperparamètres UMAP et HDBSCAN est conseillé. "
        )
    else:
        txt += (
            f"L'indice de Davies-Bouldin de <b>{dbi:.3f}</b> est élevé, révélant une faible "
            "cohésion ou séparation insuffisante des clusters. Une révision des paramètres est fortement conseillée. "
        )
    return txt


def _phrase_if(n_anom, n_total, if_mean, contam, corr_iv):
    pct = n_anom / n_total * 100
    txt = (
        f"L'Isolation Forest, paramétré avec un taux de contamination de <b>{contam*100:.0f}%</b>, "
        f"a identifié <b>{n_anom} fournisseurs</b> anormaux, soit <b>{pct:.1f}%</b> "
        f"du portefeuille de {n_total} entités. "
    )
    if if_mean * 100 > 60:
        txt += (
            f"Le score IF moyen de <b>{if_mean*100:.1f}/100</b> est élevé, "
            "signalant que les comportements déviants sont nombreux ou marqués à l'échelle du portefeuille. "
        )
    elif if_mean * 100 > 35:
        txt += (
            f"Le score IF moyen de <b>{if_mean*100:.1f}/100</b> témoigne d'un niveau de risque "
            "modéré : une minorité de fournisseurs concentre la déviance, "
            "tandis que la majorité présente des profils conformes à la norme. "
        )
    else:
        txt += (
            f"Le score IF moyen de <b>{if_mean*100:.1f}/100</b> est faible, indiquant que la "
            "grande majorité du portefeuille est statistiquement homogène et normale. "
        )
    if abs(corr_iv) > 0.70:
        txt += (
            f"La forte corrélation entre IF et VAE (<b>r = {corr_iv:.3f}</b>) confirme la "
            "convergence des deux détecteurs : les anomalies identifiées sont robustes "
            "et ne dépendent pas d'un seul algorithme. Cette convergence renforce "
            "significativement la fiabilité des alertes rouges."
        )
    elif abs(corr_iv) > 0.40:
        txt += (
            f"La corrélation modérée entre IF et VAE (<b>r = {corr_iv:.3f}</b>) indique "
            "que les deux algorithmes détectent en partie des anomalies de nature différente — "
            "une complémentarité qui capture à la fois anomalies structurelles (IF) "
            "et sémantiques profondes (VAE)."
        )
    else:
        txt += (
            f"La faible corrélation entre IF et VAE (<b>r = {corr_iv:.3f}</b>) révèle que "
            "les deux modèles capturent des dimensions très différentes de l'anomalie. "
            "Une analyse au cas par cas est recommandée pour chaque fournisseur signalé."
        )
    return txt


def _phrase_vae(recon_loss, kl_loss):
    txt = (
        "Le Variational Autoencoder (VAE), entraîné exclusivement sur les fournisseurs "
        "non-bruités identifiés par HDBSCAN, fournit une mesure de l'anomalie "
        "basée sur l'erreur de reconstruction dans l'espace latent. "
        "Cette approche deep learning capture des relations non-linéaires complexes "
        "invisibles aux méthodes classiques. "
    )
    if recon_loss < 0.05:
        txt += (
            f"La loss de reconstruction de <b>{recon_loss:.4f}</b> est exceptionnellement faible, "
            "attestant que le modèle a parfaitement appris la distribution normale du portefeuille. "
        )
    elif recon_loss < 0.20:
        txt += (
            f"La loss de reconstruction de <b>{recon_loss:.4f}</b> est très satisfaisante, "
            "indiquant que le VAE modélise fidèlement les profils fournisseurs normaux. "
        )
    elif recon_loss < 0.50:
        txt += (
            f"La loss de reconstruction de <b>{recon_loss:.4f}</b> reste acceptable mais "
            "indique une complexité du portefeuille limitant partiellement la précision du modèle. "
            "Les alertes VAE doivent être croisées avec les autres signaux du pipeline. "
        )
    else:
        txt += (
            f"La loss de reconstruction élevée de <b>{recon_loss:.4f}</b> signale que "
            "le VAE rencontre des difficultés à modéliser certains profils. "
            "Une hétérogénéité forte ou un nombre insuffisant d'époques peut en être la cause. "
        )
    txt += (
        f"La KL divergence de <b>{kl_loss:.2f}</b> "
        + (
            "reflète une régularisation bien calibrée de l'espace latent, "
            "équilibrant exploration et compression de l'information. "
            if kl_loss < 10 else
            "est élevée, indiquant que l'espace latent est fortement contraint, "
            "ce qui peut réduire la sensibilité du modèle aux anomalies subtiles. "
        )
    )
    return txt


def _phrase_shap_global(shap_df, n_features):
    if shap_df is None:
        return (
            "L'analyse SHAP n'a pas été activée lors de cette session. "
            "Activez SHAP dans la barre latérale et relancez l'analyse pour obtenir "
            "une explication variable par variable du score de risque."
        )
    top3 = shap_df.head(3)
    v1, p1 = top3.iloc[0]["Variable"], top3.iloc[0]["SHAP_pct"]
    v2, p2 = top3.iloc[1]["Variable"], top3.iloc[1]["SHAP_pct"]
    v3, p3 = top3.iloc[2]["Variable"], top3.iloc[2]["SHAP_pct"]
    concentration = p1 + p2 + p3
    txt = (
        f"L'analyse SHAP identifie, parmi les <b>{n_features} variables</b> du modèle, "
        f"les trois contributeurs principaux au score d'anomalie global : "
        f"<b>{v1}</b> ({p1:.1f}%), <b>{v2}</b> ({p2:.1f}%) et <b>{v3}</b> ({p3:.1f}%). "
    )
    if concentration > 60:
        txt += (
            f"Ces trois variables concentrent à elles seules <b>{concentration:.0f}%</b> "
            "du pouvoir explicatif total, facilitant considérablement les actions correctives ciblées. "
        )
    else:
        txt += (
            f"Ces trois variables ne totalisent que <b>{concentration:.0f}%</b> de l'explicabilité "
            "globale, reflétant une distribution diffuse du risque sur de nombreuses dimensions. "
            "Une lecture holistique du profil fournisseur est nécessaire. "
        )
    txt += (
        f"La priorité opérationnelle doit être accordée à <b>{v1}</b>, "
        "levier d'action le plus puissant pour réduire le risque à l'échelle du portefeuille."
    )
    return txt


def _phrase_score_global(score_mean, score_med, score_std, n_rouge, n_orange, n_vert,
                          n_total, seuil_vert, seuil_orange):
    pct_rouge  = n_rouge  / n_total * 100
    pct_orange = n_orange / n_total * 100
    pct_vert   = n_vert   / n_total * 100
    txt = (
        f"Le score composite moyen du portefeuille est de <b>{score_mean:.1f}/100</b> "
        f"(médiane : <b>{score_med:.1f}/100</b>, écart-type : <b>{score_std:.1f}</b>). "
    )
    if score_std > 25:
        txt += (
            "La forte dispersion des scores (σ > 25) révèle une hétérogénéité marquée "
            "du risque : les situations les plus critiques coexistent avec des fournisseurs "
            "très sains, justifiant une gestion différenciée et ciblée. "
        )
    elif score_std > 15:
        txt += (
            f"La dispersion modérée des scores (σ = {score_std:.1f}) indique une répartition "
            "équilibrée du risque, gérables avec des politiques de surveillance graduées. "
        )
    else:
        txt += (
            "La faible dispersion des scores (σ < 15) témoigne d'une grande homogénéité "
            "du portefeuille, simplifiant l'élaboration d'une politique de gestion uniforme. "
        )
    txt += (
        f"La répartition par niveaux d'alerte s'établit comme suit : "
        f"<b>{pct_vert:.0f}%</b> de fournisseurs stables (🟢 Vert, {n_vert} entités), "
        f"<b>{pct_orange:.0f}%</b> en surveillance (🟠 Orange, {n_orange} entités) "
        f"et <b>{pct_rouge:.0f}%</b> nécessitant une action immédiate (🔴 Rouge, {n_rouge} entités). "
    )
    if pct_rouge > 25:
        txt += (
            f"La proportion critique de fournisseurs en rouge (<b>{pct_rouge:.0f}%</b>) "
            "dépasse largement les seuils d'alerte habituels et requiert une mobilisation immédiate."
        )
    elif pct_rouge > 10:
        txt += (
            f"Le taux de fournisseurs en rouge (<b>{pct_rouge:.0f}%</b>) est significatif "
            "et nécessite une réponse coordonnée, bien que la situation reste maîtrisable "
            "avec des actions ciblées sur les cas les plus critiques."
        )
    else:
        txt += (
            f"Le faible taux de fournisseurs en rouge (<b>{pct_rouge:.0f}%</b>) indique "
            "un portefeuille globalement sain, avec un risque concentré sur une minorité "
            "identifiable et gérable."
        )
    return txt


# ══════════════════════════════════════════════════════════════
#  RAPPORT DE SYNTHÈSE — TEXTE NARRATIF PROFESSIONNEL
# ══════════════════════════════════════════════════════════════

def _generer_synthese_textuelle(
        n_total, n_rouge, n_orange, n_vert,
        score_mean, score_med, score_std,
        n_cl, n_br, sil, dbi,
        pct_var_pca, n_pca, n_init,
        recon_loss, kl_loss, corr_iv,
        n_anom, contam,
        p_w_cl, p_w_an, p_w_te, p_w_dt,
        shap_df, features,
        p_seuil_vert, p_seuil_orange,
        t_total, today_str):
    """Génère le rapport de synthèse complet au format texte narratif."""

    pct_rouge  = n_rouge  / n_total * 100
    pct_orange = n_orange / n_total * 100
    pct_vert   = n_vert   / n_total * 100
    pct_bruit  = n_br     / n_total * 100

    if pct_rouge > 20 or score_mean > 60:
        niveau_risque = "CRITIQUE"
        verdict_global = (
            "Le portefeuille fournisseurs présente une situation préoccupante qui requiert "
            "une attention immédiate de la Direction des Achats et du Risk Management."
        )
    elif pct_rouge > 10 or score_mean > 40:
        niveau_risque = "MODÉRÉ"
        verdict_global = (
            "Le portefeuille fournisseurs révèle des signaux de vigilance qui méritent "
            "une action coordonnée dans les prochaines semaines."
        )
    else:
        niveau_risque = "MAÎTRISÉ"
        verdict_global = (
            "Le portefeuille fournisseurs est dans un état globalement maîtrisé, "
            "avec un risque concentré sur une minorité identifiable d'entités."
        )

    qual_clustering = (
        "haute fiabilité statistique"
        if sil > 0.5 and dbi < 1.5
        else "fiabilité statistique modérée"
        if sil > 0.25
        else "fiabilité statistique limitée — recalibration conseillée"
    )

    qual_vae = (
        "excellente"
        if recon_loss < 0.05
        else "très bonne"
        if recon_loss < 0.20
        else "satisfaisante"
        if recon_loss < 0.50
        else "partielle"
    )

    qual_corr = (
        "robuste (convergence forte entre les deux détecteurs)"
        if abs(corr_iv) > 0.70
        else "complémentaire (les deux détecteurs capturent des anomalies de nature différente)"
        if abs(corr_iv) > 0.40
        else "divergente (analyse au cas par cas recommandée)"
    )

    top_shap = shap_df.iloc[0]["Variable"] if shap_df is not None else "N/A"
    top3_shap = (
        ", ".join(shap_df.head(3)["Variable"].tolist())
        if shap_df is not None else "SHAP non activé"
    )

    lines = []
    sep = "=" * 78

    lines += [
        sep,
        "RAPPORT DE SYNTHÈSE — ANALYSE DU RISQUE FOURNISSEURS",
        "Système d'Alerte Précoce par Intelligence Artificielle",
        sep,
        f"Date d'analyse    : {today_str}",
        f"Durée d'exécution : {t_total:.0f} secondes",
        f"Portefeuille      : {n_total} fournisseurs   |   {len(features)} variables analysées",
        f"Niveau de risque global : {niveau_risque}",
        "",
        "Université Mohammed V — Rabat — FSJES Agdal | Master M.I.E.L 2025–2026",
        sep,
        "",
    ]

    # ── I. RÉSUMÉ EXÉCUTIF ──────────────────────────────────────────────────
    lines += [
        "I. RÉSUMÉ EXÉCUTIF",
        "-" * 50,
        "",
        verdict_global,
        "",
        f"L'analyse a été conduite par un pipeline de machine learning non supervisé "
        f"articulant cinq algorithmes complémentaires (PCA, UMAP, HDBSCAN, Isolation Forest, "
        f"Variational Autoencoder) sur un portefeuille de {n_total} fournisseurs marocains.",
        "",
        f"Le score de risque composite moyen s'établit à {score_mean:.1f}/100 "
        f"(médiane : {score_med:.1f}/100, écart-type : {score_std:.1f}), "
        f"avec la répartition suivante :",
        f"  • {n_vert} fournisseurs stables     (🟢 Vert)   — {pct_vert:.1f}% du portefeuille",
        f"  • {n_orange} fournisseurs en surveillance (🟠 Orange) — {pct_orange:.1f}% du portefeuille",
        f"  • {n_rouge} fournisseurs en alerte critique  (🔴 Rouge)  — {pct_rouge:.1f}% du portefeuille",
        "",
    ]

    # ── II. MÉTHODOLOGIE ────────────────────────────────────────────────────
    lines += [
        "II. MÉTHODOLOGIE ET QUALITÉ DU PIPELINE ML",
        "-" * 50,
        "",
        "Le pipeline repose sur une architecture à cinq niveaux appliquée séquentiellement :",
        "",
        f"  1. PCA (Analyse en Composantes Principales)",
        f"     Réduction de {n_init} à {n_pca} dimensions, préservant {pct_var_pca:.1f}% "
        f"de la variance totale.",
        f"     Ce filtre élimine le bruit statistique et conditionne la qualité des "
        f"étapes ultérieures.",
        "",
        f"  2. UMAP (Uniform Manifold Approximation and Projection)",
        f"     Projection non-linéaire dans un espace de représentation à 2 et 3 dimensions.",
        f"     Préserve simultanément les structures locales et globales du portefeuille.",
        "",
        f"  3. HDBSCAN (Hierarchical Density-Based Spatial Clustering)",
        f"     Identification de {n_cl} cluster(s) de fournisseurs par similarité comportementale.",
        f"     {n_br} fournisseurs ({pct_bruit:.1f}%) classés comme points de bruit (profils atypiques).",
        f"     Qualité du clustering : {qual_clustering}",
        f"     Silhouette Score = {sil:.3f}  |  Davies-Bouldin Index = {dbi:.3f}",
        "",
        f"  4. Isolation Forest",
        f"     Détection de {n_anom} fournisseurs ({n_anom/n_total*100:.1f}%) statistiquement anormaux.",
        f"     Contamination paramétrée à {contam*100:.0f}% en cohérence avec le profil du dataset.",
        "",
        f"  5. Variational Autoencoder (VAE — Deep Learning)",
        f"     Détection d'anomalies par reconstruction de l'espace latent.",
        f"     Qualité de modélisation : {qual_vae} (loss = {recon_loss:.4f}, KL = {kl_loss:.2f}).",
        f"     Cohérence IF ↔ VAE : {qual_corr} (r = {corr_iv:.3f}).",
        "",
        f"  Score composite = {p_w_cl*100:.0f}% Cluster + {p_w_an*100:.0f}% Anomalie + "
        f"{p_w_te*100:.0f}% Temporel + {p_w_dt*100:.0f}% VAE",
        "",
    ]

    # ── III. EXPLICABILITÉ IA ────────────────────────────────────────────────
    lines += [
        "III. EXPLICABILITÉ DE L'INTELLIGENCE ARTIFICIELLE (SHAP)",
        "-" * 50,
        "",
    ]
    if shap_df is not None:
        lines += [
            "L'analyse SHAP (SHapley Additive exPlanations) décompose mathématiquement "
            "la contribution de chaque variable au score d'anomalie de chaque fournisseur.",
            "Cette approche garantit la transparence totale du modèle et en permet l'audit.",
            "",
            "Principe de fonctionnement :",
            "  Chaque valeur SHAP représente la part de responsabilité d'une variable "
            "dans la déviation du score d'un fournisseur par rapport à la moyenne du portefeuille.",
            "  Une valeur SHAP positive aggrave le risque ; une valeur négative le protège.",
            "",
            f"Variables les plus déterminantes à l'échelle du portefeuille :",
        ]
        for i, row in shap_df.head(5).iterrows():
            lines.append(
                f"  {i+1}. {row['Variable']:<30} contribution : {row['SHAP_pct']:.1f}%"
            )
        lines += [
            "",
            f"Variable principale (levier d'action prioritaire) : {top_shap}",
            f"Top 3 variables explicatives : {top3_shap}",
            "",
            "Interprétation opérationnelle :",
            f"  La concentration des 3 premières variables sur {shap_df.head(3)['SHAP_pct'].sum():.0f}% "
            "de l'explicabilité globale "
            + (
                "indique que le risque est piloté par un nombre restreint de facteurs — "
                "les actions correctives peuvent être ciblées et efficaces."
                if shap_df.head(3)["SHAP_pct"].sum() > 60
                else "reflète une distribution diffuse du risque — "
                "une approche holistique et multi-dimensionnelle est requise."
            ),
            "",
        ]
    else:
        lines += [
            "L'analyse SHAP n'a pas été activée pour cette session.",
            "Activez SHAP dans la barre latérale pour obtenir l'explicabilité complète.",
            "",
        ]

    # ── IV. CONCLUSIONS ET RECOMMANDATIONS ──────────────────────────────────
    lines += [
        "IV. CONCLUSIONS ET RECOMMANDATIONS STRATÉGIQUES",
        "-" * 50,
        "",
    ]

    if pct_rouge > 20:
        lines += [
            "PRIORITÉ MAXIMALE — Activation du plan de crise",
            f"Avec {pct_rouge:.0f}% du portefeuille en alerte rouge ({n_rouge} fournisseurs), "
            "une cellule de crise approvisionnement doit être activée immédiatement.",
            "Chaque fournisseur rouge doit faire l'objet d'une revue individuelle dans les "
            "5 jours ouvrés, avec identification systématique de sources alternatives.",
            "",
        ]
    elif pct_rouge > 10:
        lines += [
            "PRIORITÉ HAUTE — Revue urgente des fournisseurs critiques",
            f"Les {n_rouge} fournisseurs en rouge ({pct_rouge:.0f}%) requièrent une "
            "mobilisation des équipes Risk dans les deux semaines.",
            "Planifier des audits terrain et exiger des plans d'amélioration formels.",
            "",
        ]
    else:
        lines += [
            "SURVEILLANCE STANDARD — Portefeuille sous contrôle",
            f"Avec seulement {pct_rouge:.0f}% de fournisseurs critiques, "
            "maintenir le monitoring mensuel habituel.",
            "Concentrer les ressources d'audit sur les fournisseurs orange en priorité.",
            "",
        ]

    if sil < 0.25 or dbi > 2.5:
        lines += [
            "RECOMMANDÉ — Recalibration des paramètres ML",
            "La qualité du clustering est insuffisante (Silhouette faible ou DBI élevé).",
            "Ajuster les paramètres UMAP (n_neighbors, min_dist) et HDBSCAN "
            "(min_cluster_size, min_samples) avant de communiquer les résultats.",
            "",
        ]

    if shap_df is not None:
        lines += [
            f"RECOMMANDÉ — Audit ciblé sur la variable critique : {top_shap}",
            f"Cette variable est le principal driver de risque global du portefeuille.",
            "Déployer un suivi renforcé et automatisé de cet indicateur.",
            "",
        ]

    if pct_bruit > 15:
        lines += [
            f"RECOMMANDÉ — Investigation des fournisseurs atypiques ({n_br} entités)",
            f"Le taux de bruit HDBSCAN élevé ({pct_bruit:.0f}%) signale des fournisseurs "
            "dont le comportement ne correspond à aucun profil connu.",
            "Ces entités doivent être analysées individuellement en priorité.",
            "",
        ]

    # ── V. LIMITES ───────────────────────────────────────────────────────────
    lines += [
        "V. LIMITES ET PRÉCAUTIONS MÉTHODOLOGIQUES",
        "-" * 50,
        "",
        "Ce pipeline repose sur des algorithmes de machine learning non supervisé : "
        "aucun résultat de risque « vrai » n'a été utilisé pour entraîner les modèles.",
        "Les scores reflètent des déviations statistiques par rapport à la norme du portefeuille, "
        "et non un risque avéré au sens financier ou opérationnel.",
        "",
        "Tout score élevé doit déclencher une investigation humaine avant toute décision.",
        "La qualité des résultats est directement liée à la qualité et à la représentativité "
        "du dataset d'entrée.",
        "Les paramètres (contamination, min_cluster_size) doivent être calibrés avec les "
        "experts métier qui connaissent la réalité du portefeuille.",
        "",
        sep,
        "Rapport généré automatiquement par le Système d'Alerte Précoce — Pipeline IA",
        "Université Mohammed V — Rabat — FSJES Agdal | Master M.I.E.L 2025–2026",
        sep,
    ]

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════
#  INTERPRÉTATION INDIVIDUELLE PAR FOURNISSEUR
# ══════════════════════════════════════════════════════════════

def _interpretation_fournisseur(fid, sect, reg, fcl, scv, sif, svae, san, alv,
                                  seuil_vert, seuil_orange,
                                  cl_mean, cl_size, cl_rank,
                                  shap_vars, shap_signs, shap_cts):
    paragraphes = []

    # 1. Profil et positionnement
    ctx = f"Le fournisseur <b>{fid}</b> ({sect}, {reg}) a été analysé par le pipeline ML non supervisé. "
    if fcl == -1:
        ctx += (
            "Son profil est classifié comme <b>point de bruit</b> par HDBSCAN : "
            "il ne s'intègre dans aucun cluster cohérent du portefeuille. "
            "Cette singularité statistique en fait l'un des cas les plus atypiques "
            "de l'ensemble de données. Un point de bruit ne signifie pas nécessairement "
            "un risque extrême, mais indique un comportement suffisamment différent "
            "pour mériter une analyse individuelle détaillée."
        )
    else:
        ctx += (
            f"Il appartient au <b>Cluster {fcl}</b> ({cl_size} fournisseurs), "
            f"dont le score moyen est de <b>{cl_mean:.1f}/100</b>. "
            f"Il se positionne au <b>{cl_rank:.0f}e percentile</b> de son groupe — "
        )
        if cl_rank > 70:
            ctx += (
                "ce qui le place parmi les profils les plus risqués de sa catégorie. "
                "Son score dépasse celui de la grande majorité de ses pairs, "
                "signalant une dégradation relative de son profil au sein du groupe."
            )
        elif cl_rank > 30:
            ctx += (
                "occupant une position médiane au sein de son groupe. "
                "Son profil est représentatif de la tendance centrale du cluster, "
                "sans signal de surrisque individuel marqué."
            )
        else:
            ctx += (
                "ce qui en fait l'un des profils les plus sains de sa catégorie. "
                "Son positionnement favorable au sein du cluster constitue "
                "un signal rassurant sur la qualité de ce fournisseur."
            )
    paragraphes.append(("Profil et positionnement dans le portefeuille", ctx))

    # 2. Score composite et niveau d'alerte
    if "Rouge" in alv:
        sc_txt = (
            f"Avec un score composite de <b>{scv:.1f}/100</b>, ce fournisseur franchit "
            f"le seuil critique de {seuil_orange} et déclenche une <b>alerte rouge</b>. "
            "Ce niveau traduit une accumulation de signaux de risque convergents "
            "issus de plusieurs algorithmes indépendants, ce qui réduit significativement "
            "le risque de faux positif. "
            f"Le score Isolation Forest de <b>{sif:.1f}/100</b> et le score VAE de "
            f"<b>{svae:.1f}/100</b> "
            + (
                "se renforcent mutuellement, confirmant l'anomalie sous deux angles "
                "complémentaires (structurel et sémantique). "
                if abs(sif - svae) < 20 else
                "présentent un écart notable, suggérant que l'anomalie est "
                "principalement capturée par l'un des deux détecteurs. "
            )
            + f"Le score d'anomalie combiné atteint <b>{san:.1f}/100</b>."
        )
    elif "Orange" in alv:
        sc_txt = (
            f"Le score composite de <b>{scv:.1f}/100</b> place ce fournisseur dans la "
            f"zone de surveillance renforcée (entre {seuil_vert} et {seuil_orange}). "
            "Ce niveau intermédiaire indique la présence de signaux d'alerte qui ne "
            "justifient pas encore une action d'urgence, mais qui nécessitent un suivi "
            "rapproché pour éviter une dégradation vers le rouge. "
            f"Le score IF de <b>{sif:.1f}/100</b> et le score VAE de <b>{svae:.1f}/100</b> "
            "confirment une déviance modérée par rapport à la norme du portefeuille."
        )
    else:
        sc_txt = (
            f"Le score composite de <b>{scv:.1f}/100</b> maintient ce fournisseur bien "
            f"en deçà du seuil d'alerte vert ({seuil_vert}). Ce résultat satisfaisant "
            "traduit un profil statistiquement conforme aux fournisseurs sains du portefeuille. "
            f"Le score IF de <b>{sif:.1f}/100</b> et le score VAE de <b>{svae:.1f}/100</b> "
            "convergent vers un diagnostic de normalité, validant la stabilité de ce "
            "fournisseur sur l'ensemble des dimensions analysées."
        )
    paragraphes.append(("Score composite et niveau d'alerte", sc_txt))

    # 3. Explicabilité IA — SHAP individuel
    if shap_vars and len(shap_vars) > 0:
        v1 = shap_vars[0]; c1 = shap_cts[0]; s1 = shap_signs[0]
        vars_pos = [v for v, s in zip(shap_vars, shap_signs) if s > 0]
        vars_neg = [v for v, s in zip(shap_vars, shap_signs) if s < 0]
        shap_txt = (
            "<b>Comment l'IA a-t-elle calculé ce score ?</b> L'analyse SHAP décompose "
            "mathématiquement le score de ce fournisseur en contributions individuelles "
            "de chaque variable. Voici l'explication variable par variable :<br><br>"
            f"La variable <b>{v1}</b> est la plus déterminante pour ce fournisseur, "
            f"contribuant à hauteur de <b>{c1:.1f}%</b> de l'explication totale "
            f"et agissant dans le sens d'une "
            f"<b>{'aggravation' if s1 > 0 else 'réduction'}</b> du risque. "
        )
        if len(shap_vars) >= 2:
            shap_txt += (
                f"Les variables <b>{', '.join(shap_vars[1:min(3, len(shap_vars))])}</b> "
                "constituent les autres facteurs explicatifs majeurs.<br><br>"
            )
        if vars_pos:
            shap_txt += (
                f"<b>Facteurs qui dégradent le profil :</b> "
                f"{', '.join(['<b>' + v + '</b>' for v in vars_pos])}. "
                "Ces variables constituent les leviers d'action prioritaires "
                "pour améliorer le positionnement de ce fournisseur.<br>"
            )
        if vars_neg:
            shap_txt += (
                f"<b>Facteurs protecteurs :</b> "
                f"{', '.join(['<b>' + v + '</b>' for v in vars_neg])} "
                f"{'joue' if len(vars_neg) == 1 else 'jouent'} un rôle protecteur "
                "et contribuent à maintenir le score à son niveau actuel."
            )
    else:
        shap_txt = (
            "L'analyse SHAP n'a pas été activée pour cette session. "
            "Activez SHAP dans la barre latérale et relancez l'analyse pour obtenir "
            "une explication variable par variable."
        )
    paragraphes.append(("Explicabilité IA — Décomposition SHAP du score", shap_txt))

    # 4. Recommandation d'action
    var_cible = shap_vars[0] if shap_vars else "indicateurs SHAP critiques"
    if "Rouge" in alv:
        rec_txt = (
            f"<b>Action immédiate requise.</b> Ce fournisseur présente un niveau de risque "
            f"critique (score <b>{scv:.1f}/100</b>) qui justifie une mobilisation d'urgence. "
            "Il est recommandé d'organiser une réunion de crise dans les <b>72 heures</b>, "
            "d'activer le plan de contingence et d'identifier des sources d'approvisionnement "
            "alternatives. Un audit complet — financier, opérationnel et de conformité — "
            "doit être mandaté dans un délai de <b>deux semaines</b>. "
            f"L'indicateur <b>{var_cible}</b> doit faire l'objet d'un suivi quotidien "
            "jusqu'à la résolution de la situation critique."
        )
    elif "Orange" in alv:
        rec_txt = (
            f"<b>Surveillance renforcée.</b> Le score de <b>{scv:.1f}/100</b> indique "
            "une situation préoccupante mais non critique. Un audit de performance "
            "doit être planifié dans <b>le mois</b>, avec un passage du reporting "
            "à une fréquence hebdomadaire. Un plan de continuité doit être préparé "
            "en anticipation d'une éventuelle dégradation vers l'alerte rouge. "
            f"L'indicateur <b>{var_cible}</b> mérite une attention particulière."
        )
    else:
        rec_txt = (
            f"<b>Monitoring standard.</b> Le score de <b>{scv:.1f}/100</b> confirme "
            "la bonne santé de ce fournisseur. Le suivi mensuel habituel est suffisant. "
            "Ce fournisseur peut servir de <b>référence positive</b> pour l'évaluation "
            "des autres entités et comme benchmark de bonnes pratiques. "
            f"Continuer à monitorer <b>{var_cible}</b> dans le cadre des revues trimestrielles."
        )
    paragraphes.append(("Recommandation d'action", rec_txt))

    return paragraphes


def _rapport_fournisseur_texte(fid, sect, reg, fcl, scv, sif, svae, san, alv,
                                cl_mean, cl_size, cl_rank,
                                shap_vars, shap_signs, shap_cts,
                                seuil_vert, seuil_orange, today_str):
    """Génère le rapport individuel fournisseur au format texte brut."""
    sep = "=" * 70
    lines = [
        sep,
        f"RAPPORT INDIVIDUEL — ANALYSE DE RISQUE FOURNISSEUR",
        sep,
        f"Fournisseur    : {fid}",
        f"Secteur        : {sect}",
        f"Région         : {reg}",
        f"Date           : {today_str}",
        f"Niveau d'alerte: {alv}",
        sep,
        "",
        "I. POSITIONNEMENT DANS LE PORTEFEUILLE",
        "-" * 40,
    ]
    if fcl == -1:
        lines.append(
            f"Cluster : Point de bruit (profil atypique n'appartenant à aucun groupe cohérent)"
        )
    else:
        lines += [
            f"Cluster      : {fcl}  ({cl_size} fournisseurs dans ce groupe)",
            f"Score moyen cluster : {cl_mean:.1f}/100",
            f"Percentile   : {cl_rank:.0f}e (parmi les membres du cluster)",
        ]
    lines += [
        "",
        "II. SCORES DE RISQUE",
        "-" * 40,
        f"Score composite   : {scv:.1f} / 100",
        f"Score Isolation Forest : {sif:.1f} / 100",
        f"Score VAE         : {svae:.1f} / 100",
        f"Score Anomalie    : {san:.1f} / 100",
        f"Seuil Vert/Orange : {seuil_vert}   |   Seuil Orange/Rouge : {seuil_orange}",
        "",
        "III. EXPLICABILITÉ IA (SHAP)",
        "-" * 40,
    ]
    if shap_vars:
        lines.append("Contribution de chaque variable au score de risque :")
        lines.append("")
        for i, (v, s, c) in enumerate(zip(shap_vars, shap_signs, shap_cts), 1):
            direction = "↑ Aggrave le risque" if s > 0 else "↓ Réduit le risque"
            lines.append(f"  {i}. {v:<30} {c:.1f}%   {direction}")
        lines.append("")
        vars_pos = [v for v, s in zip(shap_vars, shap_signs) if s > 0]
        vars_neg = [v for v, s in zip(shap_vars, shap_signs) if s < 0]
        if vars_pos:
            lines.append(f"Facteurs aggravants  : {', '.join(vars_pos)}")
        if vars_neg:
            lines.append(f"Facteurs protecteurs : {', '.join(vars_neg)}")
    else:
        lines.append("SHAP non activé pour cette session.")
    lines += [
        "",
        "IV. RECOMMANDATION D'ACTION",
        "-" * 40,
    ]
    if "Rouge" in alv:
        lines += [
            "ACTION IMMÉDIATE REQUISE (score critique > seuil orange)",
            f"  - Réunion de crise dans les 72 heures",
            f"  - Activation du plan de contingence",
            f"  - Identification de sources alternatives d'approvisionnement",
            f"  - Audit complet (financier, opérationnel, conformité) sous 2 semaines",
            f"  - Suivi quotidien de : {shap_vars[0] if shap_vars else 'indicateurs clés'}",
        ]
    elif "Orange" in alv:
        lines += [
            "SURVEILLANCE RENFORCÉE (score en zone intermédiaire)",
            f"  - Audit de performance planifié dans le mois",
            f"  - Passage du reporting à une fréquence hebdomadaire",
            f"  - Préparation d'un plan de continuité",
            f"  - Suivi renforcé de : {shap_vars[0] if shap_vars else 'indicateurs clés'}",
        ]
    else:
        lines += [
            "MONITORING STANDARD (score satisfaisant)",
            f"  - Suivi mensuel habituel suffisant",
            f"  - Ce fournisseur peut servir de référence positive (benchmark)",
            f"  - Revue trimestrielle de : {shap_vars[0] if shap_vars else 'indicateurs clés'}",
        ]
    lines += [
        "",
        sep,
        "Rapport généré par le Système d'Alerte Précoce — Pipeline IA",
        "Université Mohammed V — Rabat — FSJES Agdal | Master M.I.E.L 2025–2026",
        sep,
    ]
    return "\n".join(lines)


def _rapport_fournisseur_excel(fid, sect, reg, fcl, scv, sif, svae, san, alv,
                                cl_mean, cl_size, cl_rank,
                                shap_vars, shap_signs, shap_cts,
                                seuil_vert, seuil_orange, today_str,
                                df_row):
    """Génère le rapport individuel fournisseur au format Excel (.xlsx)."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        # Onglet 1 — Résumé
        resume_data = {
            "Champ": [
                "Fournisseur", "Secteur", "Région", "Date d'analyse",
                "Niveau d'alerte", "Cluster HDBSCAN",
                "Score composite /100", "Score Isolation Forest /100",
                "Score VAE /100", "Score Anomalie /100",
                "Seuil Vert/Orange", "Seuil Orange/Rouge",
                "Score moyen du cluster", "Taille du cluster",
                "Percentile dans le cluster",
            ],
            "Valeur": [
                fid, sect, reg, today_str,
                alv, "Point de bruit" if fcl == -1 else str(fcl),
                f"{scv:.1f}", f"{sif:.1f}", f"{svae:.1f}", f"{san:.1f}",
                str(seuil_vert), str(seuil_orange),
                f"{cl_mean:.1f}" if fcl != -1 else "N/A",
                str(cl_size) if fcl != -1 else "N/A",
                f"{cl_rank:.0f}e" if fcl != -1 else "N/A",
            ]
        }
        pd.DataFrame(resume_data).to_excel(writer, sheet_name="Résumé", index=False)

        # Onglet 2 — SHAP
        if shap_vars:
            shap_data = {
                "Rang": list(range(1, len(shap_vars) + 1)),
                "Variable": shap_vars,
                "Contribution (%)": [round(c, 1) for c in shap_cts],
                "Direction": ["Aggrave le risque" if s > 0 else "Réduit le risque"
                               for s in shap_signs],
                "Valeur SHAP": [round(s, 4) for s in shap_signs],
            }
            pd.DataFrame(shap_data).to_excel(writer, sheet_name="Explicabilité SHAP", index=False)

        # Onglet 3 — Données brutes du fournisseur
        pd.DataFrame([df_row]).to_excel(writer, sheet_name="Données brutes", index=False)

        # Onglet 4 — Recommandations
        if "Rouge" in alv:
            actions = [
                "Réunion de crise dans les 72 heures",
                "Activation du plan de contingence",
                "Identification de sources alternatives",
                "Audit complet sous 2 semaines",
                f"Suivi quotidien de : {shap_vars[0] if shap_vars else 'indicateurs clés'}",
            ]
            priorite = "IMMÉDIATE"
        elif "Orange" in alv:
            actions = [
                "Audit de performance planifié dans le mois",
                "Passage du reporting à une fréquence hebdomadaire",
                "Préparation d'un plan de continuité",
                f"Suivi renforcé de : {shap_vars[0] if shap_vars else 'indicateurs clés'}",
            ]
            priorite = "HAUTE"
        else:
            actions = [
                "Suivi mensuel habituel",
                "Utiliser comme benchmark de bonnes pratiques",
                f"Revue trimestrielle de : {shap_vars[0] if shap_vars else 'indicateurs clés'}",
            ]
            priorite = "STANDARD"

        rec_data = {
            "Priorité": [priorite] * len(actions),
            "Action recommandée": actions,
        }
        pd.DataFrame(rec_data).to_excel(writer, sheet_name="Recommandations", index=False)

    output.seek(0)
    return output.getvalue()


# ══════════════════════════════════════════════════════════════
#  RAPPORT SYNTHÈSE EXÉCUTIVE (pour onglet global)
# ══════════════════════════════════════════════════════════════

def _synthese_executive_html(n_total, n_rouge, n_orange, n_vert, score_mean,
                              n_cl, n_br, sil, dbi, pct_var_pca, n_pca, n_init,
                              recon_loss, corr_iv, n_anom, contam):
    pct_rouge = n_rouge / n_total * 100
    if pct_rouge > 20 or score_mean > 60:
        situation = (
            "Le portefeuille fournisseurs présente une situation <b>préoccupante</b> "
            "qui requiert une attention immédiate de la Direction des Achats."
        )
        niveau_glob = "CRITIQUE"; couleur_glob = "#C00000"
    elif pct_rouge > 10 or score_mean > 40:
        situation = (
            "Le portefeuille fournisseurs révèle des <b>signaux de vigilance</b> "
            "qui méritent une action coordonnée dans les prochaines semaines."
        )
        niveau_glob = "MODÉRÉ"; couleur_glob = "#C55A11"
    else:
        situation = (
            "Le portefeuille fournisseurs est dans un état <b>globalement maîtrisé</b>, "
            "avec un risque concentré sur une minorité identifiable d'entités."
        )
        niveau_glob = "MAÎTRISÉ"; couleur_glob = "#375623"

    if sil > 0.5 and dbi < 1.5:
        fiabilite = f"haute fiabilité statistique (Silhouette = {sil:.3f}, DBI = {dbi:.3f})"
    elif sil > 0.25:
        fiabilite = f"fiabilité statistique modérée (Silhouette = {sil:.3f}, DBI = {dbi:.3f})"
    else:
        fiabilite = f"fiabilité statistique limitée (Silhouette = {sil:.3f} — recalibration conseillée)"

    synthese = (
        f"L'analyse conduite par le pipeline ML non supervisé sur les <b>{n_total} fournisseurs</b> "
        f"du portefeuille marocain livre les enseignements suivants. {situation}<br><br>"
        f"Le modèle a structuré l'espace fournisseurs en <b>{n_cl} cluster{'s' if n_cl>1 else ''}</b> "
        f"via HDBSCAN (<b>{n_br} points de bruit</b>), avec une <b>{fiabilite}</b>. "
        f"La réduction dimensionnelle PCA ({n_init}D → {n_pca}D) préserve "
        f"<b>{pct_var_pca:.1f}%</b> de la variance, garantissant l'intégrité de l'information.<br><br>"
        f"Sur le plan de la détection d'anomalies, l'Isolation Forest signale "
        f"<b>{n_anom} fournisseurs</b> ({n_anom/n_total*100:.1f}%) comme statistiquement "
        f"déviants, avec une corrélation IF-VAE de <b>r = {corr_iv:.3f}</b>, "
        + (
            "confirmant la robustesse croisée des deux détecteurs. "
            if abs(corr_iv) > 0.6 else
            "révélant la complémentarité des deux approches de détection. "
        )
        + f"La loss VAE de <b>{recon_loss:.4f}</b> indique "
        + (
            "une excellente "
            if recon_loss < 0.1 else
            "une bonne "
            if recon_loss < 0.30 else
            "une reconstruction partielle de la "
        )
        + f"modélisation de la distribution normale du portefeuille.<br><br>"
        f"Le score composite moyen s'établit à <b>{score_mean:.1f}/100</b>, avec "
        f"<b>{n_vert} fournisseurs stables</b> (🟢 {n_vert/n_total*100:.0f}%), "
        f"<b>{n_orange} en surveillance</b> (🟠 {n_orange/n_total*100:.0f}%) "
        f"et <b>{n_rouge} en alerte critique</b> (🔴 {n_rouge/n_total*100:.0f}%)."
    )
    return synthese, niveau_glob, couleur_glob


def _recommandations(n_rouge, n_orange, n_vert, n_total, score_mean,
                      sil, dbi, n_cl, n_br, shap_df):
    pct_rouge = n_rouge / n_total * 100
    recs = []
    if pct_rouge > 20:
        recs.append(("🔴 Activation du plan de crise", "PRIORITÉ MAXIMALE", "#C00000",
                      f"Avec <b>{pct_rouge:.0f}%</b> du portefeuille en alerte rouge "
                      f"(<b>{n_rouge} fournisseurs</b>), une cellule de crise approvisionnement "
                      "doit être activée immédiatement. Chaque fournisseur rouge doit faire "
                      "l'objet d'une revue individuelle dans les 5 jours ouvrés, "
                      "avec identification systématique de sources alternatives."))
    elif pct_rouge > 10:
        recs.append(("🔴 Revue urgente des fournisseurs critiques", "PRIORITÉ HAUTE", "#C00000",
                      f"Les <b>{n_rouge} fournisseurs</b> en rouge ({pct_rouge:.0f}%) requièrent "
                      "une mobilisation des équipes Risk dans les deux semaines. "
                      "Planifier des audits terrain et exiger des plans d'amélioration formels "
                      "avec des jalons de suivi mensuels."))
    else:
        recs.append(("✅ Portefeuille sous contrôle", "SURVEILLANCE STANDARD", "#375623",
                      f"Seulement <b>{pct_rouge:.0f}%</b> de fournisseurs critiques. "
                      "Maintenir le monitoring mensuel habituel et concentrer les ressources "
                      "d'audit sur les fournisseurs orange en priorité."))
    if sil < 0.25 or dbi > 2.5:
        recs.append(("⚙️ Recalibration des paramètres ML", "RECOMMANDÉ", "#7B2D8B",
                      "La qualité du clustering est insuffisante. "
                      "Ajuster les paramètres <b>UMAP</b> (n_neighbors, min_dist) "
                      "et <b>HDBSCAN</b> (min_cluster_size, min_samples) "
                      "avant de communiquer les résultats aux parties prenantes."))
    if shap_df is not None:
        v_top = shap_df.iloc[0]["Variable"]
        recs.append(("🧠 Audit ciblé — variable critique", "RECOMMANDÉ", "#2E5496",
                      f"La variable <b>{v_top}</b> est le principal driver de risque global. "
                      "Déployer un suivi renforcé et automatisé de cet indicateur "
                      "pour l'ensemble du portefeuille."))
    if n_br / n_total > 0.15:
        recs.append(("🔬 Investigation des fournisseurs atypiques", "RECOMMANDÉ", "#C55A11",
                      f"Le taux de bruit HDBSCAN élevé (<b>{n_br/n_total*100:.0f}%</b>) "
                      f"signale <b>{n_br} fournisseurs</b> dont le comportement ne correspond "
                      "à aucun profil connu. Ces entités doivent être analysées individuellement."))
    return recs


# ──────────────────────────────────────────────────────────────
#  BARRE LATERALE
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Paramètres")
    st.markdown("---")
    st.markdown("### 📊 Résultats de l'analyse")
    _sidebar_results = st.empty()
    st.markdown("---")
    st.markdown("### 💡 Proposition de paramétrage")
    st.caption("Recommandations calculées sur votre dataset")
    _sidebar_param_guide = st.empty()
    st.markdown("---")
    st.markdown("### UMAP")
    p_neighbors   = st.slider("n_neighbors",        5,  50, 15)
    st.caption("↑ Grand = structure globale · Petit = détail local")
    p_min_dist    = st.slider("min_dist",          0.0, 0.5, 0.1, 0.05)
    st.caption("↑ Grand = clusters étalés · Petit = clusters compacts")
    st.markdown("### HDBSCAN")
    p_min_cluster = st.slider("min_cluster_size",  3,  30, 10)
    st.caption("↑ Grand = moins de clusters, plus stables")
    p_min_samples = st.slider("min_samples",       1,  15,  5)
    st.caption("↑ Grand = plus conservateur, plus de bruit")
    st.markdown("### Isolation Forest")
    p_contam      = st.slider("Contamination (%)", 1,  20,  5) / 100
    st.caption("↑ Grand = plus de fournisseurs détectés anormaux")
    st.markdown("### Poids score composite")
    p_w_cl = st.slider("Poids Cluster (%)",        10, 60, 35) / 100
    p_w_an = st.slider("Poids Anomalie (%)",       10, 60, 30) / 100
    p_w_te = st.slider("Poids Temporel (%)",        5, 40, 20) / 100
    p_w_dt = max(0.0, 1.0 - p_w_cl - p_w_an - p_w_te)
    st.info(f"Poids DTW (auto) : {p_w_dt*100:.0f}%")
    st.markdown(f"""
<div style='font-size:0.75rem;margin-top:4px'>
  <span style='background:#1F3864;color:white;padding:2px 6px;border-radius:3px'>Cl {p_w_cl*100:.0f}%</span>
  <span style='background:#C00000;color:white;padding:2px 6px;border-radius:3px'>An {p_w_an*100:.0f}%</span>
  <span style='background:#375623;color:white;padding:2px 6px;border-radius:3px'>Te {p_w_te*100:.0f}%</span>
  <span style='background:#7B2D8B;color:white;padding:2px 6px;border-radius:3px'>DT {p_w_dt*100:.0f}%</span>
</div>""", unsafe_allow_html=True)
    st.markdown("### SHAP")
    p_shap     = st.checkbox("Calculer SHAP", value=True)
    p_shap_top = st.slider("Top N variables", 5, 30, 15)
    st.markdown("### Seuils d'alerte")
    p_seuil_vert   = st.slider("Seuil Vert / Orange",  10, 45, 29)
    p_seuil_orange = st.slider("Seuil Orange / Rouge", 40, 80, 59)
    st.markdown(f"""
<div style='font-size:0.75rem;margin-top:6px;padding:6px 8px;background:#f9f9f9;border-radius:5px'>
  🟢 0 – {p_seuil_vert} &nbsp;|&nbsp; 🟠 {p_seuil_vert+1} – {p_seuil_orange} &nbsp;|&nbsp; 🔴 {p_seuil_orange+1} – 100
</div>""", unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Université Mohammed V — Rabat — FSJES Agdal\nMaster M.I.E.L · 2025–2026")

# ──────────────────────────────────────────────────────────────
#  EN-TÊTE
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-box">
  <h1>🔍 Système d'Alerte Précoce — Risque Fournisseurs Maroc</h1>
  <p>Pipeline ML : UMAP → HDBSCAN → Isolation Forest → VAE → SHAP</p>
  <p style='color:#93b8dc;font-size:0.8rem;margin-top:6px'>
    Université Mohammed V — Rabat — FSJES Agdal &nbsp;·&nbsp; Master M.I.E.L &nbsp;·&nbsp; 2025–2026
  </p>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
#  UPLOAD
# ──────────────────────────────────────────────────────────────
st.markdown("### 📁 Étape 1 — Chargez votre dataset")
fichier = st.file_uploader(
    "Importez votre fichier Excel (.xlsx) ou CSV (.csv)",
    type=["xlsx", "csv"],
)
if fichier is None:
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    c1.info("**Étape 1** — Chargez votre dataset ci-dessus")
    c2.info("**Étape 2** — Ajustez les paramètres (barre gauche)")
    c3.info("**Étape 3** — Cliquez sur Lancer l'analyse")
    st.stop()

@st.cache_data(show_spinner=False)
def lire(contenu, nom):
    if nom.endswith(".xlsx"):
        df_raw = pd.read_excel(io.BytesIO(contenu), header=None, nrows=15)
        header_row = 0; best_score = 0
        for i in range(len(df_raw)):
            row = df_raw.iloc[i]
            score = row.apply(lambda x: isinstance(x, str) and len(str(x).strip()) > 1).sum()
            if score > best_score:
                best_score = score; header_row = i
        df = pd.read_excel(io.BytesIO(contenu), header=header_row)
        df = df.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)
        return df
    df = pd.read_csv(io.BytesIO(contenu))
    return df.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)

with st.spinner("Lecture du fichier…"):
    df = lire(fichier.read(), fichier.name)

st.success(f"✅  {fichier.name} — {df.shape[0]} fournisseurs × {df.shape[1]} colonnes")
with st.expander("👁️  Aperçu (5 premières lignes)"):
    st.dataframe(df.head(), use_container_width=True)

features = [c for c in df.columns
            if c not in EXCLURE and pd.api.types.is_numeric_dtype(df[c])]
with st.expander(f"🔢  {len(features)} variables numériques pour le ML"):
    cols = st.columns(4)
    for i, f in enumerate(features):
        cols[i % 4].markdown(f"- `{f}`")

if len(features) == 0:
    st.error("❌ Aucune variable numérique détectée."); st.stop()

X_brut = df[features].copy().apply(pd.to_numeric, errors="coerce").astype("float64")
if X_brut.isnull().all(axis=None):
    st.error("❌ Toutes les valeurs manquantes."); st.stop()

# ── Guide paramétrage sidebar ──
_n_fournisseurs = len(df); _n_features = len(features)
_nan_global_pct = round(X_brut.isnull().sum().sum() / (_n_fournisseurs * _n_features) * 100, 1)
_rec_neighbors  = int(np.clip(int(np.sqrt(_n_fournisseurs)), 8, 30))
_rec_min_dist   = 0.05 if _n_fournisseurs < 150 else 0.10 if _n_fournisseurs < 500 else 0.15
_rec_min_cluster= max(3, int(_n_fournisseurs * 0.04))
_rec_min_samples= max(1, _rec_min_cluster // 2)
_rec_contam     = 5 if _nan_global_pct < 10 else 8 if _nan_global_pct < 20 else 10
_has_temporal   = any(c in features for c in ["PSI_Score","Changepoint_PELT","Tendance_OTD_6M","OTD_Pct"])
_rec_w_te       = 25 if _has_temporal else 10
_rec_w_cl = 35; _rec_w_an = 30
_rec_w_dt = max(0, 100 - _rec_w_cl - _rec_w_an - _rec_w_te)
_rec_shap_top   = min(30, max(5, _n_features))
_rec_seuil_vert = 29; _rec_seuil_orange = 59

_sidebar_param_guide.markdown(f"""
<div style='background:#EEF4FB;border-left:4px solid #2E5496;padding:10px 12px;border-radius:6px;font-size:0.77rem;line-height:1.55'>
<b>📌 Dataset :</b> {_n_fournisseurs} fournisseurs × {_n_features} variables<br>
<b>NaN global :</b> {_nan_global_pct}% · <b>Temporel :</b> {"✅" if _has_temporal else "❌"}
<hr style='margin:7px 0;border:none;border-top:1px solid #cdd7e7'>
<b>🔵 UMAP</b> → n_neighbors=<b>{_rec_neighbors}</b> · min_dist=<b>{_rec_min_dist}</b><br>
<b>🟢 HDBSCAN</b> → min_cluster_size=<b>{_rec_min_cluster}</b> · min_samples=<b>{_rec_min_samples}</b><br>
<b>🔴 IF</b> → Contamination=<b>{_rec_contam}%</b><br>
<b>⚖️ Poids</b> → Cl {_rec_w_cl}% · An {_rec_w_an}% · Te {_rec_w_te}% · DT {_rec_w_dt}%<br>
<b>🚦 Seuils</b> → Vert/Orange={_rec_seuil_vert} · Orange/Rouge={_rec_seuil_orange}
</div>
""", unsafe_allow_html=True)

st.markdown("---")
st.markdown("### 🚀 Étape 2 — Lancez l'analyse")
if not st.button("▶  Lancer l'analyse complète", type="primary", use_container_width=True):
    st.info("👆 Cliquez sur le bouton — durée estimée : 3 à 5 minutes")
    st.stop()

_ph_kpi  = st.empty()
_ph_tabs = st.empty()

# ──────────────────────────────────────────────────────────────
#  PIPELINE ML
# ──────────────────────────────────────────────────────────────
barre = st.progress(0, text="Démarrage…"); log = st.empty(); t_debut = time.time()

def avancer(msg, pct, ok=False):
    ic = "✅" if ok else "⏳"
    barre.progress(pct, text=f"{ic}  {msg}"); log.info(f"{ic}  {msg}")

# 1. Prétraitement
avancer("Étape 1/7 — Prétraitement", 5)
imputer = SimpleImputer(strategy="median"); scaler = RobustScaler()
X_imp = imputer.fit_transform(X_brut.values); X_sc = scaler.fit_transform(X_imp)
nan_counts = X_brut.isnull().sum(); nan_pct = (nan_counts / len(X_brut) * 100).round(1)
total_nan = int(nan_counts.sum()); total_cells = X_brut.shape[0] * X_brut.shape[1]
pct_nan_global = round(total_nan / total_cells * 100, 2)
vars_sans_nan = int((nan_counts == 0).sum()); vars_avec_nan = int((nan_counts > 0).sum())
top_vars_norm = list(X_brut.var().sort_values(ascending=False).head(min(6, len(features))).index)
X_sc_df = pd.DataFrame(X_sc, columns=features)
avancer("Prétraitement terminé", 12, ok=True)

# 2. PCA
avancer("Étape 2/7 — PCA", 15)
pca = PCA(n_components=0.95, random_state=42); X_pca = pca.fit_transform(X_sc)
n_pca = pca.n_components_
avancer(f"PCA : {X_sc.shape[1]}D → {n_pca}D", 22, ok=True)

# 3. UMAP
avancer("Étape 3/7 — UMAP (30 à 40 secondes…)", 25)
X_u3 = umap.UMAP(n_components=3, n_neighbors=p_neighbors, min_dist=p_min_dist, random_state=42).fit_transform(X_pca)
X_u2 = umap.UMAP(n_components=2, n_neighbors=p_neighbors, min_dist=p_min_dist, random_state=42).fit_transform(X_pca)
avancer("UMAP terminé", 42, ok=True)

# 4. HDBSCAN
avancer("Étape 4/7 — HDBSCAN", 46)
cl = hdbscan.HDBSCAN(min_cluster_size=p_min_cluster, min_samples=p_min_samples,
                      metric="euclidean", prediction_data=True)
labels = cl.fit_predict(X_u3)
n_cl = len(set(labels)) - (1 if -1 in labels else 0)
n_br = int((labels == -1).sum())
mask = labels != -1
sil = silhouette_score(X_u3[mask], labels[mask]) if mask.sum() > 10 else 0.0
dbi = davies_bouldin_score(X_u3[mask], labels[mask]) if mask.sum() > 10 else 9.9
avancer(f"HDBSCAN : {n_cl} clusters + {n_br} anomalies", 57, ok=True)

# 5. Isolation Forest
avancer("Étape 5/7 — Isolation Forest", 60)
iso = IsolationForest(n_estimators=200, contamination=p_contam, random_state=42, n_jobs=-1)
iso.fit(X_sc)
if_r = iso.decision_function(X_sc)
if_sc = 1 - (if_r - if_r.min()) / (if_r.max() - if_r.min())
n_anom = int((iso.predict(X_sc) == -1).sum())
avancer(f"Isolation Forest : {n_anom} anomalies", 68, ok=True)

# 6. VAE
avancer("Étape 6/7 — VAE", 70)
class VAE(nn.Module):
    def __init__(self, d, l=8):
        super().__init__()
        h = max(d // 2, l * 4)
        self.enc = nn.Sequential(nn.Linear(d, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.1),
                                  nn.Dropout(0.2), nn.Linear(h, h//2), nn.LeakyReLU(0.1))
        self.mu = nn.Linear(h//2, l); self.lv = nn.Linear(h//2, l)
        self.dec = nn.Sequential(nn.Linear(l, h//2), nn.LeakyReLU(0.1),
                                  nn.Linear(h//2, h), nn.BatchNorm1d(h),
                                  nn.LeakyReLU(0.1), nn.Linear(h, d))
    def forward(self, x):
        h = self.enc(x); mu, lv = self.mu(h), self.lv(h)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
        return self.dec(z), mu, lv

Xn = torch.FloatTensor(X_sc[labels != -1])
ld = DataLoader(TensorDataset(Xn), batch_size=32, shuffle=True)
vae = VAE(X_sc.shape[1]); opt = optim.Adam(vae.parameters(), lr=1e-3); vae.train()
for _ in range(60):
    for (b,) in ld:
        opt.zero_grad(); r, mu, lv = vae(b)
        loss = nn.functional.mse_loss(r, b, reduction="sum") \
             - 5e-4 * torch.sum(1 + lv - mu.pow(2) - lv.exp())
        loss.backward(); opt.step()
vae.eval()
with torch.no_grad():
    Xt = torch.FloatTensor(X_sc)
    r_all, mu_all, lv_all = vae(Xt)
    ve = nn.functional.mse_loss(r_all, Xt, reduction="none").mean(dim=1).numpy()
    vae_recon_loss = float(nn.functional.mse_loss(r_all, Xt).item())
    vae_kl_loss = float(-0.5 * torch.sum(1 + lv_all - mu_all.pow(2) - lv_all.exp()).item() / len(Xt))
vae_sc = (ve - ve.min()) / (ve.max() - ve.min())
anom = (if_sc + vae_sc) / 2
avancer("VAE terminé", 80, ok=True)

# 7. Score composite
avancer("Étape 7/7 — Score composite", 84)
cr = {c: float(if_sc[labels == c].mean()) if c != -1 else 1.0 for c in set(labels)}
cc = np.array([cr[c] for c in labels])
def gcol(n):
    return df[n].fillna(0).astype(float).values if n in df.columns else np.zeros(len(df))
derive = (0.4 * np.clip(gcol("PSI_Score") / 0.5, 0, 1)
        + 0.4 * gcol("Changepoint_PELT")
        + 0.2 * np.clip(np.abs(gcol("Tendance_OTD_6M")) / 10, 0, 1))
score_100 = np.clip(
    (p_w_cl * cc + p_w_an * anom + p_w_te * derive + p_w_dt * vae_sc) * 100, 0, 100)

def alerte(s):
    if s <= p_seuil_vert:   return "🟢 Vert"
    if s <= p_seuil_orange: return "🟠 Orange"
    return "🔴 Rouge"

alertes  = np.array([alerte(s) for s in score_100])
n_vert   = int((alertes == "🟢 Vert").sum())
n_orange = int((alertes == "🟠 Orange").sum())
n_rouge  = int((alertes == "🔴 Rouge").sum())

df_res = df.copy()
df_res["Cluster_HDBSCAN"] = labels
df_res["Score_IF"]        = np.round(if_sc * 100, 1)
df_res["Score_VAE"]       = np.round(vae_sc * 100, 1)
df_res["Score_Anomalie"]  = np.round(anom * 100, 1)
df_res["Score_Risque_ML"] = np.round(score_100, 1)
df_res["Alerte_ML"]       = alertes
df_res["Priorite_ML"]     = ["IMMÉDIAT" if a == "🔴 Rouge" else "SURVEILLANCE"
                              if a == "🟠 Orange" else "STANDARD" for a in alertes]
t_total = time.time() - t_debut
avancer(f"Pipeline complet en {t_total:.0f} secondes", 90, ok=True)

# SHAP
shap_values = None; shap_df = None
if p_shap:
    avancer("Calcul SHAP…", 93)
    try:
        exp = shap.TreeExplainer(iso)
        shap_values = exp.shap_values(X_sc)
        ma = np.abs(shap_values).mean(axis=0)
        shap_df = pd.DataFrame({
            "Variable": features, "SHAP_abs": ma,
            "SHAP_pct": (ma / ma.sum() * 100).round(1),
        }).sort_values("SHAP_abs", ascending=False).reset_index(drop=True)
        df_res["Top_Variable_SHAP"] = [
            features[int(np.argmax(np.abs(shap_values[i])))] for i in range(len(df))]
        avancer("SHAP terminé", 98, ok=True)
    except Exception as e:
        st.warning(f"SHAP non disponible : {e}")

barre.progress(100, text="✅  Analyse terminée !")
log.success(f"✅  {len(df)} fournisseurs analysés en {t_total:.0f} secondes")
corr_iv = float(np.corrcoef(if_sc, vae_sc)[0, 1])
TODAY = _date_mod.today().strftime("%d/%m/%Y")

# Sidebar résultats
_pct_v = round(n_vert/len(df)*100); _pct_o = round(n_orange/len(df)*100); _pct_r = round(n_rouge/len(df)*100)
_sil_ok = "✅" if sil > 0.50 else "⚠️"; _dbi_ok = "✅" if dbi < 1.50 else "⚠️"
_sidebar_results.markdown(f"""
<div style='font-size:0.82rem;line-height:1.7'>
<div style='background:#f0f4fa;border-radius:7px;padding:10px 12px;margin-bottom:6px'>
  <b style='color:#1F3864'>🏭 {len(df)}</b> fournisseurs · <b>{n_cl}</b> clusters · <b>{n_br}</b> bruit<br>
  <b>⏱️ {t_total:.0f}s</b> · Score moyen : <b>{score_100.mean():.1f}/100</b>
</div>
<div style='background:#d4edda;border-left:4px solid #375623;border-radius:5px;padding:7px 10px;margin-bottom:4px'>🟢 <b>Vert</b> — {n_vert} ({_pct_v}%)</div>
<div style='background:#fff3cd;border-left:4px solid #C55A11;border-radius:5px;padding:7px 10px;margin-bottom:4px'>🟠 <b>Orange</b> — {n_orange} ({_pct_o}%)</div>
<div style='background:#f8d7da;border-left:4px solid #C00000;border-radius:5px;padding:7px 10px;margin-bottom:6px'>🔴 <b>Rouge</b> — {n_rouge} ({_pct_r}%)</div>
<div style='background:#f9f9f9;border-radius:5px;padding:7px 10px;font-size:0.75rem'>
  Silhouette : <b>{sil:.3f}</b> {_sil_ok} · DBI : <b>{dbi:.3f}</b> {_dbi_ok}
</div></div>
""", unsafe_allow_html=True)
st.markdown("---")

# ──────────────────────────────────────────────────────────────
#  KPI
# ──────────────────────────────────────────────────────────────
with _ph_kpi.container():
    st.markdown("### 📊 Résultats")
    k1,k2,k3,k4,k5,k6 = st.columns(6)
    k1.markdown(f'<div class="kpi-card"><div class="kpi-val">{len(df)}</div><div class="kpi-lab">Fournisseurs</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-card"><div class="kpi-val">{n_cl}</div><div class="kpi-lab">Clusters ML</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-card" style="border-color:#4CAF50"><div class="kpi-val" style="color:#375623">{n_vert}</div><div class="kpi-lab">🟢 Vert</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-card" style="border-color:#FF9800"><div class="kpi-val" style="color:#C55A11">{n_orange}</div><div class="kpi-lab">🟠 Orange</div></div>', unsafe_allow_html=True)
    k5.markdown(f'<div class="kpi-card" style="border-color:#C00000"><div class="kpi-val" style="color:#C00000">{n_rouge}</div><div class="kpi-lab">🔴 Rouge</div></div>', unsafe_allow_html=True)
    k6.markdown(f'<div class="kpi-card"><div class="kpi-val">{score_100.mean():.1f}</div><div class="kpi-lab">Score moyen</div></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("📏 Métriques de validation ML", expanded=False):
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Silhouette",     f"{sil:.3f}", delta="✅ > 0.50" if sil > 0.50 else "⚠️")
        m2.metric("Davies-Bouldin", f"{dbi:.3f}", delta="✅ < 1.50" if dbi < 1.50 else "⚠️")
        m3.metric("Anomalies IF",   n_anom)
        m4.metric("Anomalies HDBSCAN", n_br)

# ──────────────────────────────────────────────────────────────
#  ONGLETS ANALYTIQUES
# ──────────────────────────────────────────────────────────────
with _ph_tabs.container():
    t1, t2, t3, t4, t5 = st.tabs([
        "📌 Clusters UMAP",
        "🔬 Anomalies",
        "🧠 SHAP",
        "📋 Tableau",
        "📐 Métriques Algorithmes",
    ])
    dp = df.copy()
    dp["UMAP1"] = X_u2[:,0]; dp["UMAP2"] = X_u2[:,1]
    dp["Cluster"] = ["Anomalie" if c==-1 else f"Cluster {c}" for c in labels]
    dp["Alerte"] = alertes; dp["Score"] = np.round(score_100,1)
    hv = [c for c in ["ID_Fournisseur","Secteur","Region_Maroc"] if c in dp.columns]

    with t1:
        st.subheader("Projection UMAP 2D")
        choix = st.radio("Colorier par :", ["Alerte","Cluster","Score"], horizontal=True)
        if choix == "Alerte":
            fig = px.scatter(dp, x="UMAP1", y="UMAP2", color="Alerte",
                             color_discrete_map=COULEURS, hover_data=hv+["Score"],
                             title="UMAP 2D — Niveaux d'alerte", template="plotly_white", height=520)
        elif choix == "Cluster":
            fig = px.scatter(dp, x="UMAP1", y="UMAP2", color="Cluster",
                             hover_data=hv+["Score"],
                             title="UMAP 2D — Clusters HDBSCAN", template="plotly_white", height=520)
        else:
            fig = px.scatter(dp, x="UMAP1", y="UMAP2", color="Score",
                             color_continuous_scale="RdYlGn_r", hover_data=hv,
                             title="UMAP 2D — Score de risque", template="plotly_white", height=520)
        fig.update_traces(marker=dict(size=8, opacity=0.82, line=dict(width=0.5, color="white")))
        fig.update_layout(font=dict(family="Arial", size=11), title_font=dict(size=14, color="#1F3864"))
        st.plotly_chart(fig, use_container_width=True)

        # Camembert alertes compact
        fig_p = px.pie(
            names=["🟢 Vert","🟠 Orange","🔴 Rouge"],
            values=[n_vert, n_orange, n_rouge],
            color=["🟢 Vert","🟠 Orange","🔴 Rouge"],
            color_discrete_map=COULEURS,
            title="Répartition des alertes", hole=0.4
        )
        fig_p.update_traces(textinfo="label+percent+value", textposition="outside")
        st.plotly_chart(fig_p, use_container_width=True)

    with t2:
        st.subheader("Scores d'anomalie — Isolation Forest vs VAE")
        cc1, cc2 = st.columns(2)
        fig_if = px.scatter(x=X_u2[:,0], y=X_u2[:,1], color=if_sc*100,
                            color_continuous_scale="RdYlGn_r",
                            labels={"x":"UMAP1","y":"UMAP2","color":"Score IF"},
                            title="Score Isolation Forest", template="plotly_white", height=420)
        fig_if.update_traces(marker=dict(size=7, opacity=0.8))
        cc1.plotly_chart(fig_if, use_container_width=True)
        fig_vae_p = px.scatter(x=X_u2[:,0], y=X_u2[:,1], color=vae_sc*100,
                               color_continuous_scale="RdYlGn_r",
                               labels={"x":"UMAP1","y":"UMAP2","color":"Score VAE"},
                               title="Score VAE", template="plotly_white", height=420)
        fig_vae_p.update_traces(marker=dict(size=7, opacity=0.8))
        cc2.plotly_chart(fig_vae_p, use_container_width=True)
        fig_sc = px.scatter(x=if_sc*100, y=vae_sc*100, color=alertes,
                            color_discrete_map=COULEURS,
                            labels={"x":"Score IF (×100)","y":"Score VAE (×100)"},
                            title=f"Corrélation IF vs VAE (r = {corr_iv:.3f})",
                            template="plotly_white", height=420)
        fig_sc.add_shape(type="line", x0=0, y0=0, x1=100, y1=100,
                          line=dict(dash="dash", color="gray", width=1))
        fig_sc.update_traces(marker=dict(size=8, opacity=0.75, line=dict(width=0.4, color="white")))
        st.plotly_chart(fig_sc, use_container_width=True)

    with t3:
        st.subheader("Importance SHAP des variables")
        if shap_df is None:
            st.info("Cochez **Calculer SHAP** dans la barre latérale et relancez.")
        else:
            top = shap_df.head(p_shap_top)
            colors = ["#C00000" if v > 10 else "#C55A11" if v > 5 else "#2E5496"
                      for v in top["SHAP_pct"]]
            fig_s = go.Figure(go.Bar(
                x=top["SHAP_pct"], y=top["Variable"], orientation="h",
                marker_color=colors,
                text=[f"{v:.1f}%" for v in top["SHAP_pct"]], textposition="outside"
            ))
            fig_s.update_layout(
                title=dict(text=f"Top {p_shap_top} variables — Contribution au score d'anomalie",
                           font=dict(size=14, color="#1F3864")),
                xaxis_title="Contribution (%)", yaxis=dict(autorange="reversed"),
                height=max(420, p_shap_top*27), template="plotly_white",
                font=dict(family="Arial", size=11), margin=dict(l=10, r=80, t=50, b=40)
            )
            st.plotly_chart(fig_s, use_container_width=True)
            st.dataframe(
                top[["Variable","SHAP_pct"]].rename(columns={"SHAP_pct":"Contribution (%)"}),
                use_container_width=True, height=350
            )

    with t4:
        st.subheader("Tableau des fournisseurs")
        f1, f2, f3 = st.columns(3)
        sel  = f1.multiselect("Alertes", ["🔴 Rouge","🟠 Orange","🟢 Vert"],
                              default=["🔴 Rouge","🟠 Orange"])
        smin = f2.slider("Score min", 0, 100, 0)
        smax = f3.slider("Score max", 0, 100, 100)
        df_f = df_res[
            df_res["Alerte_ML"].isin(sel) &
            (df_res["Score_Risque_ML"] >= smin) &
            (df_res["Score_Risque_ML"] <= smax)
        ].sort_values("Score_Risque_ML", ascending=False)
        st.info(f"**{len(df_f)} fournisseurs** affichés sur {len(df_res)}")
        afficher = [c for c in ["ID_Fournisseur","Secteur","Region_Maroc","Alerte_ML",
                                 "Score_Risque_ML","Score_IF","Score_VAE","Cluster_HDBSCAN",
                                 "Priorite_ML","Top_Variable_SHAP"] if c in df_f.columns]
        st.dataframe(df_f[afficher], use_container_width=True, height=420)
        csv = df_res.to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️  Télécharger les résultats (CSV)", data=csv,
                            file_name="resultats_alertes_fournisseurs.csv",
                            mime="text/csv", type="primary")

    with t5:
        st.subheader("📐 Métriques détaillées par algorithme")
        st.markdown("Évaluation quantitative de chaque étape du pipeline ML.")

        # PCA
        st.markdown("---")
        st.markdown("### 🔵 PCA — Réduction de dimensionnalité")
        pca_exp = pca.explained_variance_ratio_; pca_cum = pca_exp.cumsum()
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Dimensions initiales", X_sc.shape[1])
        p2.metric("Composantes retenues", n_pca,
                   delta=f"Réduction {(1-n_pca/X_sc.shape[1])*100:.0f}%")
        p3.metric("Variance expliquée", f"{pca_cum[-1]*100:.1f}%",
                   delta="✅ ≥ 95%" if pca_cum[-1] >= 0.95 else "⚠️ < 95%")
        p4.metric("Var. 1ère composante", f"{pca_exp[0]*100:.1f}%")
        cp1, cp2 = st.columns(2)
        fig_scree = go.Figure()
        fig_scree.add_bar(x=list(range(1,len(pca_exp)+1)), y=pca_exp*100,
                           name="Var. individuelle", marker_color="#2E5496")
        fig_scree.add_scatter(x=list(range(1,len(pca_cum)+1)), y=pca_cum*100,
                               mode="lines+markers", name="Var. cumulée",
                               line=dict(color="#C00000", width=2), marker=dict(size=5))
        fig_scree.add_hline(y=95, line_dash="dash", line_color="#375623",
                             annotation_text="Seuil 95%")
        fig_scree.update_layout(title="Scree Plot", xaxis_title="Composante",
                                  yaxis_title="Variance (%)", template="plotly_white",
                                  height=360, legend=dict(orientation="h", y=-0.25),
                                  font=dict(family="Arial", size=11))
        cp1.plotly_chart(fig_scree, use_container_width=True)
        df_pca_tab = pd.DataFrame({
            "Composante": [f"PC{i+1}" for i in range(min(n_pca, 15))],
            "Var. individuelle (%)": (pca_exp[:15]*100).round(2),
            "Var. cumulée (%)": (pca_cum[:15]*100).round(2)
        })
        cp2.markdown("**Variance par composante (top 15)**")
        cp2.dataframe(df_pca_tab, use_container_width=True, height=340)

        # UMAP
        st.markdown("---")
        st.markdown("### 🟣 UMAP — Projection non-linéaire")
        u1, u2, u3, u4 = st.columns(4)
        u1.metric("Dimensions entrée", n_pca); u2.metric("Dimensions sortie", "2D / 3D")
        u3.metric("n_neighbors", p_neighbors); u4.metric("min_dist", p_min_dist)
        cu1, cu2 = st.columns(2)
        fig_dens = go.Figure(go.Histogram2dContour(
            x=X_u2[:,0], y=X_u2[:,1], colorscale="Blues", ncontours=18, showscale=True))
        fig_dens.update_layout(title="Densité UMAP 2D", xaxis_title="UMAP1",
                                 yaxis_title="UMAP2", template="plotly_white",
                                 height=360, font=dict(family="Arial", size=11))
        cu1.plotly_chart(fig_dens, use_container_width=True)
        cl_sizes = pd.Series(labels).value_counts().reset_index()
        cl_sizes.columns = ["Cluster","Taille"]
        cl_sizes["Label"] = cl_sizes["Cluster"].apply(lambda x: "Bruit (-1)" if x==-1 else f"C{x}")
        cl_sizes["Couleur"] = cl_sizes["Cluster"].apply(lambda x: "#C00000" if x==-1 else "#2E5496")
        fig_cls = go.Figure(go.Bar(x=cl_sizes["Label"], y=cl_sizes["Taille"],
                                    marker_color=cl_sizes["Couleur"],
                                    text=cl_sizes["Taille"], textposition="outside"))
        fig_cls.update_layout(title="Taille des clusters HDBSCAN",
                               xaxis_title="Cluster", yaxis_title="Nb fournisseurs",
                               template="plotly_white", height=360,
                               font=dict(family="Arial", size=11))
        cu2.plotly_chart(fig_cls, use_container_width=True)

        # HDBSCAN métriques
        st.markdown("---")
        st.markdown("### 🟠 HDBSCAN — Qualité du clustering")
        h1, h2, h3, h4, h5 = st.columns(5)
        h1.metric("Clusters trouvés", n_cl)
        h2.metric("Points bruit", n_br, delta=f"{n_br/len(labels)*100:.1f}%")
        h3.metric("Silhouette Score", f"{sil:.3f}",
                   delta="✅>0.5" if sil>0.5 else ("⚠️ Moyen" if sil>0.25 else "❌ Faible"))
        h4.metric("Davies-Bouldin", f"{dbi:.3f}",
                   delta="✅<1.5" if dbi<1.5 else ("⚠️ Moyen" if dbi<2.5 else "❌ Élevé"))
        h5.metric("min_cluster_size", p_min_cluster)
        gh1, gh2 = st.columns(2)
        fig_sil_g = go.Figure(go.Indicator(mode="gauge+number+delta", value=sil,
            delta={"reference":0.5,"increasing":{"color":"#375623"},"decreasing":{"color":"#C00000"}},
            gauge={"axis":{"range":[-1,1]},"bar":{"color":"#2E5496"},
                   "steps":[{"range":[-1,0],"color":"#ffcccc"},{"range":[0,0.25],"color":"#ffe0b2"},
                             {"range":[0.25,0.5],"color":"#fff9c4"},{"range":[0.5,1],"color":"#ccffcc"}],
                   "threshold":{"line":{"color":"#C00000","width":3},"thickness":0.8,"value":0.5}},
            title={"text":"Silhouette Score<br><span style='font-size:.8em'>[-1→1 | Bon > 0.5]</span>"},
            number={"font":{"size":40}}))
        fig_sil_g.update_layout(height=300, font=dict(family="Arial", size=12))
        fig_dbi_g = go.Figure(go.Indicator(mode="gauge+number+delta", value=dbi,
            delta={"reference":1.5,"increasing":{"color":"#C00000"},"decreasing":{"color":"#375623"}},
            gauge={"axis":{"range":[0,5]},"bar":{"color":"#C55A11"},
                   "steps":[{"range":[0,1.5],"color":"#ccffcc"},{"range":[1.5,2.5],"color":"#fff9c4"},
                             {"range":[2.5,5],"color":"#ffcccc"}],
                   "threshold":{"line":{"color":"#C00000","width":3},"thickness":0.8,"value":1.5}},
            title={"text":"Davies-Bouldin Index<br><span style='font-size:.8em'>[0→∞ | Bon < 1.5]</span>"},
            number={"font":{"size":40}}))
        fig_dbi_g.update_layout(height=300, font=dict(family="Arial", size=12))
        gh1.plotly_chart(fig_sil_g, use_container_width=True)
        gh2.plotly_chart(fig_dbi_g, use_container_width=True)

        # Isolation Forest
        st.markdown("---")
        st.markdown("### 🔴 Isolation Forest")
        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Estimateurs", 200); i2.metric("Contamination", f"{p_contam*100:.0f}%")
        i3.metric("Anomalies", n_anom, delta=f"{n_anom/len(df)*100:.1f}%")
        i4.metric("Score IF moyen", f"{if_sc.mean()*100:.1f}/100")
        ci1, ci2 = st.columns(2)
        df_if_cl = pd.DataFrame({"Label":["Bruit" if l==-1 else f"C{l}" for l in labels],
                                   "Score_IF":if_sc*100})
        fig_ifb = px.box(df_if_cl, x="Label", y="Score_IF", color="Label",
                          title="Score IF par cluster", template="plotly_white",
                          height=360, points="outliers")
        fig_ifb.update_layout(showlegend=False, font=dict(family="Arial", size=11))
        ci1.plotly_chart(fig_ifb, use_container_width=True)
        fig_corr_vae = px.scatter(x=if_sc*100, y=vae_sc*100,
                                   color=["Bruit" if l==-1 else f"C{l}" for l in labels],
                                   labels={"x":"Score IF","y":"Score VAE","color":"Cluster"},
                                   title=f"Corrélation IF ↔ VAE (r={corr_iv:.3f})",
                                   template="plotly_white", height=360, opacity=0.7)
        fig_corr_vae.add_shape(type="line", x0=0, y0=0, x1=100, y1=100,
                                 line=dict(dash="dash", color="gray", width=1))
        ci2.plotly_chart(fig_corr_vae, use_container_width=True)

        # VAE
        st.markdown("---")
        st.markdown("### 🟡 VAE — Variational Autoencoder")
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Dim. entrée/latente", f"{X_sc.shape[1]}/8"); v2.metric("Époques", 60)
        v3.metric("Loss reconstruction", f"{vae_recon_loss:.4f}",
                   delta="✅" if vae_recon_loss < 0.5 else "⚠️")
        v4.metric("KL (moy.)", f"{vae_kl_loss:.2f}")

        # Récapitulatif qualité pipeline
        st.markdown("---")
        st.markdown("### 📋 Récapitulatif — Qualité du pipeline")
        recap = {
            "Algorithme": ["PCA","UMAP","HDBSCAN","Isolation Forest","VAE"],
            "Rôle": ["Réduction dimensionnalité","Projection non-linéaire 2D/3D",
                     "Clustering par densité","Détection anomalies (arbres)",
                     "Détection anomalies (deep learning)"],
            "Métrique clé": [
                f"Variance : {pca_cum[-1]*100:.1f}%",
                f"n_neighbors={p_neighbors}, min_dist={p_min_dist}",
                f"Silhouette={sil:.3f} | DBI={dbi:.3f}",
                f"Anomalies : {n_anom} ({n_anom/len(df)*100:.1f}%)",
                f"Recon.={vae_recon_loss:.4f} | KL={vae_kl_loss:.2f}"
            ],
            "Statut": [
                "✅" if pca_cum[-1] >= 0.95 else "⚠️", "✅",
                "✅" if sil > 0.5 and dbi < 1.5 else ("⚠️" if sil > 0.25 else "❌"),
                "✅" if n_anom > 0 else "⚠️",
                "✅" if vae_recon_loss < 0.5 else "⚠️"
            ]
        }
        st.dataframe(pd.DataFrame(recap), use_container_width=True, hide_index=True)

st.markdown("---")

# ══════════════════════════════════════════════════════════════
#  RAPPORT D'INTERPRÉTATION IA
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div style='background:linear-gradient(135deg,#1F3864,#2E5496);
padding:22px 30px;border-radius:12px;margin:28px 0 22px'>
<h2 style='color:white;margin:0;font-size:1.5rem'>
  🧠 Rapport d'Interprétation — Analyse IA du Pipeline ML
</h2>
<p style='color:#BDD7EE;margin:8px 0 0;font-size:0.9rem'>
  Interprétation textuelle intelligente · Entièrement hors ligne ·
  Calibrée sur les résultats réels de votre analyse
</p>
</div>
""", unsafe_allow_html=True)

rap1, rap2, rap3 = st.tabs([
    "🌐 Rapport Global du Portefeuille",
    "📄 Rapport Individuel par Fournisseur",
    "📝 Rapport de Synthèse",
])

# ════════════════════════════════════════════════════════════
#  RAP1 — RAPPORT GLOBAL
# ════════════════════════════════════════════════════════════
with rap1:
    st.markdown(f"""
    <div style='background:#F0F4FF;border:1px solid #BDD7EE;border-radius:10px;
    padding:20px 28px;margin-bottom:22px'>
    <h2 style='color:#1F3864;margin:0;font-size:1.25rem'>
      🌐 Rapport d'Interprétation Globale du Portefeuille
    </h2>
    <p style='color:#595959;margin:6px 0 0;font-size:0.85rem'>
      Université Mohammed V — Rabat — FSJES Agdal &nbsp;|&nbsp;
      Master M.I.E.L · 2025–2026 &nbsp;|&nbsp; {TODAY}<br>
      Dataset : <b>{len(df)} fournisseurs</b> × <b>{len(features)} variables</b>
      &nbsp;|&nbsp; Durée analyse : <b>{t_total:.0f} secondes</b>
    </p>
    </div>""", unsafe_allow_html=True)

    # 1. SYNTHÈSE EXÉCUTIVE
    st.markdown("### 1. Synthèse Exécutive")
    _syn, _niv, _col = _synthese_executive_html(
        n_total=len(df), n_rouge=n_rouge, n_orange=n_orange, n_vert=n_vert,
        score_mean=score_100.mean(), n_cl=n_cl, n_br=n_br, sil=sil, dbi=dbi,
        pct_var_pca=pca.explained_variance_ratio_.cumsum()[-1]*100,
        n_pca=n_pca, n_init=X_sc.shape[1],
        recon_loss=vae_recon_loss, corr_iv=corr_iv,
        n_anom=n_anom, contam=p_contam
    )
    st.markdown(f"""
    <div class='rapport-ia-bloc'>
      <div class='rapport-ia-titre'>
        <span style='background:{_col};color:white;padding:3px 12px;border-radius:12px;
        font-size:0.82rem;margin-right:10px'>{_niv}</span>
        Synthèse Exécutive — {len(df)} Fournisseurs Analysés
      </div>
      <span class='rapport-ia-tag'>ML Non Supervisé</span>
      <span class='rapport-ia-tag'>Pipeline 5 Algorithmes</span>
      <span class='rapport-ia-tag'>100% Hors Ligne</span>
      <hr class='ia-sep'>
      {_syn}
    </div>""", unsafe_allow_html=True)

    _gi1, _gi2, _gi3 = st.columns(3)
    _pct_v = n_vert/len(df)*100; _pct_o = n_orange/len(df)*100; _pct_r = n_rouge/len(df)*100
    _gi1.markdown(f'<div class="kpi-card" style="border-color:#4CAF50"><div class="kpi-val" style="color:#375623">{_pct_v:.0f}%</div><div class="kpi-lab">🟢 Stables ({n_vert})</div></div>', unsafe_allow_html=True)
    _gi2.markdown(f'<div class="kpi-card" style="border-color:#FF9800"><div class="kpi-val" style="color:#C55A11">{_pct_o:.0f}%</div><div class="kpi-lab">🟠 Surveillance ({n_orange})</div></div>', unsafe_allow_html=True)
    _gi3.markdown(f'<div class="kpi-card" style="border-color:#C00000"><div class="kpi-val" style="color:#C00000">{_pct_r:.0f}%</div><div class="kpi-lab">🔴 Action immédiate ({n_rouge})</div></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # 2. INTERPRÉTATION PAR ALGORITHME
    st.markdown("### 2. Interprétation Algorithmique Détaillée")
    _pca_cum_r = pca.explained_variance_ratio_.cumsum()
    _pca_exp_r = pca.explained_variance_ratio_

    for _titre_algo, _tag_list, _contenu in [
        ("🔵 PCA — Réduction de Dimensionnalité",
         [f"Variance préservée : {_pca_cum_r[-1]*100:.1f}%", f"{X_sc.shape[1]}D → {n_pca}D"],
         _phrase_pca(n_pca, X_sc.shape[1], _pca_cum_r[-1]*100, _pca_exp_r[0]*100)),
        ("🟣 UMAP — Projection Non-Linéaire",
         [f"n_neighbors = {p_neighbors}", f"min_dist = {p_min_dist}"],
         _phrase_umap(p_neighbors, p_min_dist, len(df))),
        ("🟠 HDBSCAN — Clustering par Densité",
         [f"{n_cl} clusters", f"{n_br} points de bruit",
          f"Silhouette = {sil:.3f}", f"DBI = {dbi:.3f}"],
         _phrase_hdbscan(n_cl, n_br, len(df), sil, dbi)),
        ("🔴 Isolation Forest — Détection d'Anomalies",
         [f"{n_anom} anomalies ({n_anom/len(df)*100:.1f}%)",
          f"Contamination = {p_contam*100:.0f}%", f"r IF-VAE = {corr_iv:.3f}"],
         _phrase_if(n_anom, len(df), if_sc.mean(), p_contam, corr_iv)),
        ("🟡 VAE — Variational Autoencoder",
         [f"Loss reconstruction = {vae_recon_loss:.4f}", f"KL = {vae_kl_loss:.2f}"],
         _phrase_vae(vae_recon_loss, vae_kl_loss)),
        ("🧠 SHAP — Explicabilité du Modèle",
         [f"{len(features)} variables",
          f"Top : {shap_df.iloc[0]['Variable']}" if shap_df is not None else "SHAP désactivé"],
         _phrase_shap_global(shap_df, len(features))),
    ]:
        _tags_html = "".join([f"<span class='rapport-ia-tag'>{t}</span>" for t in _tag_list])
        st.markdown(f"""
        <div class='rapport-ia-bloc'>
          <div class='rapport-ia-titre'>{_titre_algo}</div>
          {_tags_html}
          <hr class='ia-sep'>
          {_contenu}
        </div>""", unsafe_allow_html=True)

    # 3. SCORE COMPOSITE
    st.markdown("### 3. Interprétation du Score Composite")
    _txt_score = _phrase_score_global(
        score_100.mean(), float(np.median(score_100)), score_100.std(),
        n_rouge, n_orange, n_vert, len(df), p_seuil_vert, p_seuil_orange
    )
    _css_sc = ("rapport-ia-rouge" if n_rouge/len(df) > 0.15
               else "rapport-ia-orange" if n_rouge/len(df) > 0.05
               else "rapport-ia-vert")
    st.markdown(f"""
    <div class='rapport-ia-bloc {_css_sc}'>
      <div class='rapport-ia-titre'>🏆 Score Composite — Analyse du Portefeuille</div>
      <span class='rapport-ia-tag'>Score moyen : {score_100.mean():.1f}/100</span>
      <span class='rapport-ia-tag'>Médiane : {np.median(score_100):.1f}/100</span>
      <span class='rapport-ia-tag'>σ = {score_100.std():.1f}</span>
      <hr class='ia-sep'>
      {_txt_score}
    </div>""", unsafe_allow_html=True)

    # 4. RECOMMANDATIONS
    st.markdown("### 4. Recommandations Stratégiques")
    for _tr, _pr, _co, _tx in _recommandations(
            n_rouge, n_orange, n_vert, len(df), score_100.mean(),
            sil, dbi, n_cl, n_br, shap_df):
        st.markdown(f"""
        <div class='rapport-ia-bloc' style='border-left-color:{_co}'>
          <div class='rapport-ia-titre'>{_tr}</div>
          <span style='background:{_co};color:white;padding:2px 12px;border-radius:12px;
          font-size:0.75rem;font-weight:600;display:inline-block;margin-bottom:12px'>{_pr}</span>
          <hr class='ia-sep'>
          {_tx}
        </div>""", unsafe_allow_html=True)

    # 5. LIMITES
    st.markdown("### 5. Limites et Précautions Méthodologiques")
    st.markdown("""
    <div class='rapport-ia-bloc' style='border-left-color:#7B2D8B;background:#FAF5FF'>
      <div class='rapport-ia-titre'>⚠️ Points de Vigilance Méthodologiques</div>
      <span class='rapport-ia-tag' style='background:#7B2D8B'>ML Non Supervisé</span>
      <span class='rapport-ia-tag' style='background:#7B2D8B'>Sans vérité terrain</span>
      <hr class='ia-sep'>
      L'ensemble de ce pipeline repose sur des algorithmes de <b>machine learning non supervisé</b> :
      aucun résultat de risque « vrai » n'a été utilisé pour entraîner les modèles.
      Les scores reflètent des <b>déviations statistiques par rapport à la norme du portefeuille</b>,
      et non un risque avéré au sens financier ou opérationnel du terme.
      <hr class='ia-sep'>
      Tout score élevé doit déclencher une <b>investigation humaine</b> avant toute décision.
      La qualité des résultats est directement liée à la qualité et à la représentativité
      du dataset d'entrée. Les paramètres doivent être calibrés avec les experts métier.
      Le VAE ayant été entraîné sur les fournisseurs « normaux » identifiés par HDBSCAN,
      sa performance dépend de la représentativité de cet ensemble d'entraînement.
    </div>
    """, unsafe_allow_html=True)

    _csv_g = df_res.to_csv(index=False).encode("utf-8-sig")
    st.download_button("⬇️ Télécharger les résultats complets (CSV)",
                        data=_csv_g, file_name="rapport_global_fournisseurs.csv",
                        mime="text/csv", type="primary", use_container_width=True)


# ════════════════════════════════════════════════════════════
#  RAP2 — RAPPORT INDIVIDUEL
# ════════════════════════════════════════════════════════════
with rap2:
    st.markdown("""
    <div style='background:#F0F4FF;border:1px solid #BDD7EE;border-radius:10px;
    padding:18px 26px;margin-bottom:18px'>
    <h2 style='color:#1F3864;margin:0;font-size:1.2rem'>
      📄 Rapport d'Interprétation Individuel
    </h2>
    <p style='color:#595959;margin:5px 0 0;font-size:0.85rem'>
      Analyse textuelle complète par fournisseur — profil, scores, explicabilité IA par variable,
      recommandation d'action. Téléchargeable en Excel et en texte.
    </p>
    </div>""", unsafe_allow_html=True)

    _opts = (df_res["ID_Fournisseur"].tolist()
             if "ID_Fournisseur" in df_res.columns else list(df_res.index))
    _id_sel = st.selectbox("🔍 Sélectionnez un fournisseur", _opts, key="sel_rapport_ia")
    _idx = (df_res[df_res["ID_Fournisseur"] == _id_sel].index[0]
            if "ID_Fournisseur" in df_res.columns else _id_sel)
    _lig = df_res.loc[_idx]

    _scv  = float(_lig["Score_Risque_ML"])
    _alv  = str(_lig["Alerte_ML"])
    _fid  = str(_lig.get("ID_Fournisseur", f"Index {_idx}"))
    _sect = str(_lig.get("Secteur", "N/A"))
    _reg  = str(_lig.get("Region_Maroc", "N/A"))
    _fcl  = int(_lig["Cluster_HDBSCAN"])
    _sif  = float(_lig["Score_IF"])
    _svae = float(_lig["Score_VAE"])
    _san  = float(_lig["Score_Anomalie"])

    if _fcl != -1:
        _cl_scores = score_100[labels == _fcl]
        _cl_mean   = float(_cl_scores.mean())
        _cl_size   = len(_cl_scores)
        _cl_rank   = float(np.sum(_cl_scores < _scv) / len(_cl_scores) * 100)
    else:
        _cl_mean = 100.0; _cl_size = 0; _cl_rank = 100.0

    _shap_vars=[]; _shap_signs=[]; _shap_cts=[]
    if shap_values is not None:
        _pos  = df_res.index.get_loc(_idx)
        _sv   = shap_values[_pos]
        _top5 = np.argsort(np.abs(_sv))[::-1][:5]
        _tot  = np.abs(_sv).sum() + 1e-10
        _shap_vars  = [features[j] for j in _top5]
        _shap_signs = [float(_sv[j]) for j in _top5]
        _shap_cts   = [abs(_sv[j])/_tot*100 for j in _top5]

    _paragraphes = _interpretation_fournisseur(
        fid=_fid, sect=_sect, reg=_reg, fcl=_fcl,
        scv=_scv, sif=_sif, svae=_svae, san=_san, alv=_alv,
        seuil_vert=p_seuil_vert, seuil_orange=p_seuil_orange,
        cl_mean=_cl_mean, cl_size=_cl_size, cl_rank=_cl_rank,
        shap_vars=_shap_vars, shap_signs=_shap_signs, shap_cts=_shap_cts,
    )

    _color_f = "#C00000" if "Rouge" in _alv else "#C55A11" if "Orange" in _alv else "#375623"
    _css_f   = "rapport-ia-rouge" if "Rouge" in _alv else "rapport-ia-orange" if "Orange" in _alv else "rapport-ia-vert"
    _cll_f   = "Anomalie / Bruit" if _fcl == -1 else f"Cluster {_fcl}"

    st.markdown(f"""
    <div class='rapport-ia-bloc {_css_f}' style='border-left-color:{_color_f}'>
      <div class='rapport-ia-titre'>
        <span style='background:{_color_f};color:white;padding:3px 14px;border-radius:12px;
        font-size:0.85rem;margin-right:10px'>{_alv}</span>
        Rapport d'Interprétation — {_fid}
      </div>
      <span class='rapport-ia-tag' style='background:{_color_f}'>{_sect}</span>
      <span class='rapport-ia-tag' style='background:{_color_f}'>{_reg}</span>
      <span class='rapport-ia-tag' style='background:{_color_f}'>{_cll_f}</span>
      <hr class='ia-sep'>
      <div style='display:flex;gap:28px;flex-wrap:wrap'>
        <div><b style='font-size:1.8rem;color:{_color_f}'>{_scv:.1f}</b>
             <br><span style='font-size:0.78rem;color:#666'>Score composite /100</span></div>
        <div><b style='font-size:1.8rem;color:#1F3864'>{_sif:.1f}</b>
             <br><span style='font-size:0.78rem;color:#666'>Score IF /100</span></div>
        <div><b style='font-size:1.8rem;color:#C55A11'>{_svae:.1f}</b>
             <br><span style='font-size:0.78rem;color:#666'>Score VAE /100</span></div>
        <div><b style='font-size:1.8rem;color:#7B2D8B'>{_san:.1f}</b>
             <br><span style='font-size:0.78rem;color:#666'>Score Anomalie /100</span></div>
      </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    for _num, (_titre_p, _texte_p) in enumerate(_paragraphes, 1):
        _is_last = (_num == len(_paragraphes))
        _style   = f"border-left-color:{_color_f}" if _is_last else ""
        _css_p   = f"rapport-ia-bloc {_css_f}" if _is_last else "rapport-ia-bloc"
        st.markdown(f"""
        <div class='{_css_p}' style='{_style}'>
          <div class='rapport-ia-titre'>{_num}. {_titre_p}</div>
          <hr class='ia-sep'>
          {_texte_p}
        </div>""", unsafe_allow_html=True)

    # Tableau SHAP détaillé
    if shap_values is not None and len(_shap_vars) > 0:
        st.markdown("---")
        st.markdown("#### 📊 Détail des facteurs SHAP — Explication variable par variable")
        _rows = ""
        for _rk, (_vn, _sign, _ct) in enumerate(zip(_shap_vars, _shap_signs, _shap_cts), 1):
            _di = "↑ Aggrave" if _sign > 0 else "↓ Réduit"
            _dc = "#C00000" if _sign > 0 else "#375623"
            _bg = "#FFF8F8" if _sign > 0 else "#F8FFF8"
            try:    _vb = round(float(df.loc[_idx, _vn]), 3)
            except: _vb = "N/A"
            _bw = int(_ct * 3); _bc = "#C00000" if _sign > 0 else "#375623"
            _rows += (
                f"<tr style='background:{_bg};border-bottom:1px solid #eee'>"
                f"<td style='padding:8px;text-align:center;font-weight:700'>{_rk}</td>"
                f"<td style='padding:8px;font-weight:700;color:#1F3864'>{_vn}</td>"
                f"<td style='padding:8px;text-align:center'><code>{_vb}</code></td>"
                f"<td style='padding:8px;text-align:center;font-weight:700'>{_ct:.1f}%</td>"
                f"<td style='padding:8px;color:{_dc};font-weight:600'>{_di}</td>"
                f"<td style='padding:8px'><span class='shap-bar' "
                f"style='width:{_bw}px;background:{_bc}'></span></td></tr>"
            )
        st.markdown(
            "<table style='width:100%;border-collapse:collapse;font-family:Arial;font-size:13px'>"
            "<tr style='background:#1F3864;color:white'>"
            "<th style='padding:8px'>Rang</th><th>Variable</th><th>Valeur actuelle</th>"
            "<th>Contribution</th><th>Direction</th><th>Intensité</th></tr>"
            + _rows + "</table>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

    # Profil radar
    _rv = [v for v in ["OTD_Pct","Altman_ZScore","Score_ESG","Stabilite_Politique",
                        "Score_IF","Current_Ratio","Dependance_Mono"] if v in df_res.columns]
    if len(_rv) >= 3:
        st.markdown("---")
        st.markdown("#### 📡 Profil radar — Positionnement relatif")
        _ra1, _ra2 = st.columns([3, 2])
        _vn_r = []
        for _v in _rv:
            _d = df_res[_v].dropna()
            _vn_r.append(float(np.clip(
                (float(df_res.loc[_idx, _v]) - _d.min()) / (_d.max() - _d.min() + 1e-10), 0, 1) * 100))
        _fig_rad = go.Figure(go.Scatterpolar(
            r=_vn_r + [_vn_r[0]], theta=_rv + [_rv[0]], fill="toself",
            fillcolor="rgba(46,84,150,0.15)", line=dict(color="#2E5496", width=2)))
        _fig_rad.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            title=dict(text=f"Profil normalisé — {_fid}", font=dict(color="#1F3864", size=13)),
            height=380, showlegend=False, font=dict(family="Arial", size=10))
        _ra1.plotly_chart(_fig_rad, use_container_width=True)
        _df_rad = pd.DataFrame({
            "Variable": _rv,
            "Valeur brute": [round(float(df_res.loc[_idx, _v]), 2) for _v in _rv],
            "Score normalisé": [round(_v2, 1) for _v2 in _vn_r],
            "Niveau": ["🔴 Élevé" if _v2 > 70 else "🟠 Modéré" if _v2 > 40 else "🟢 Faible"
                       for _v2 in _vn_r],
        })
        _ra2.markdown("**Dimensions radar**")
        _ra2.dataframe(_df_rad, use_container_width=True, hide_index=True)

    # ── TÉLÉCHARGEMENTS INDIVIDUELS ──────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### ⬇️ Télécharger ce rapport")
    dl1, dl2 = st.columns(2)

    # Excel
    _excel_bytes = _rapport_fournisseur_excel(
        fid=_fid, sect=_sect, reg=_reg, fcl=_fcl,
        scv=_scv, sif=_sif, svae=_svae, san=_san, alv=_alv,
        cl_mean=_cl_mean, cl_size=_cl_size, cl_rank=_cl_rank,
        shap_vars=_shap_vars, shap_signs=_shap_signs, shap_cts=_shap_cts,
        seuil_vert=p_seuil_vert, seuil_orange=p_seuil_orange,
        today_str=TODAY, df_row=_lig,
    )
    dl1.download_button(
        f"📊 Télécharger en Excel (.xlsx)",
        data=_excel_bytes,
        file_name=f"rapport_{_fid}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True, type="primary"
    )

    # Texte
    _txt_bytes = _rapport_fournisseur_texte(
        fid=_fid, sect=_sect, reg=_reg, fcl=_fcl,
        scv=_scv, sif=_sif, svae=_svae, san=_san, alv=_alv,
        cl_mean=_cl_mean, cl_size=_cl_size, cl_rank=_cl_rank,
        shap_vars=_shap_vars, shap_signs=_shap_signs, shap_cts=_shap_cts,
        seuil_vert=p_seuil_vert, seuil_orange=p_seuil_orange,
        today_str=TODAY,
    ).encode("utf-8")
    dl2.download_button(
        f"📄 Télécharger en Texte (.txt)",
        data=_txt_bytes,
        file_name=f"rapport_{_fid}.txt",
        mime="text/plain",
        use_container_width=True,
    )


# ════════════════════════════════════════════════════════════
#  RAP3 — RAPPORT DE SYNTHÈSE (TEXTE NARRATIF)
# ════════════════════════════════════════════════════════════
with rap3:
    st.markdown("""
    <div style='background:#F0F4FF;border:1px solid #BDD7EE;border-radius:10px;
    padding:18px 26px;margin-bottom:18px'>
    <h2 style='color:#1F3864;margin:0;font-size:1.2rem'>
      📝 Rapport de Synthèse — Format Professionnel
    </h2>
    <p style='color:#595959;margin:5px 0 0;font-size:0.85rem'>
      Rapport narratif complet rédigé comme un vrai rapport humain —
      méthodologie, explicabilité IA, conclusions et recommandations stratégiques.
    </p>
    </div>""", unsafe_allow_html=True)

    _synthese_txt = _generer_synthese_textuelle(
        n_total=len(df), n_rouge=n_rouge, n_orange=n_orange, n_vert=n_vert,
        score_mean=score_100.mean(), score_med=float(np.median(score_100)),
        score_std=score_100.std(),
        n_cl=n_cl, n_br=n_br, sil=sil, dbi=dbi,
        pct_var_pca=pca.explained_variance_ratio_.cumsum()[-1]*100,
        n_pca=n_pca, n_init=X_sc.shape[1],
        recon_loss=vae_recon_loss, kl_loss=vae_kl_loss, corr_iv=corr_iv,
        n_anom=n_anom, contam=p_contam,
        p_w_cl=p_w_cl, p_w_an=p_w_an, p_w_te=p_w_te, p_w_dt=p_w_dt,
        shap_df=shap_df, features=features,
        p_seuil_vert=p_seuil_vert, p_seuil_orange=p_seuil_orange,
        t_total=t_total, today_str=TODAY,
    )

    # Affichage structuré dans l'interface
    pct_rouge_s  = n_rouge / len(df) * 100
    pct_orange_s = n_orange / len(df) * 100
    pct_vert_s   = n_vert / len(df) * 100

    if pct_rouge_s > 20 or score_100.mean() > 60:
        _col_s = "#C00000"; _niv_s = "CRITIQUE"
    elif pct_rouge_s > 10 or score_100.mean() > 40:
        _col_s = "#C55A11"; _niv_s = "MODÉRÉ"
    else:
        _col_s = "#375623"; _niv_s = "MAÎTRISÉ"

    st.markdown(f"""
    <div class='synthese-bloc' style='border-color:{_col_s}'>
      <div style='text-align:center;margin-bottom:24px'>
        <span style='background:{_col_s};color:white;padding:6px 24px;border-radius:20px;
        font-size:1.0rem;font-weight:700;letter-spacing:0.08em'>{_niv_s}</span>
        <h2 style='color:#1F3864;margin:14px 0 4px;font-size:1.3rem'>
          Rapport de Synthèse — Analyse du Risque Fournisseurs
        </h2>
        <p style='color:#595959;font-size:0.88rem;margin:0'>
          {TODAY} &nbsp;|&nbsp; {len(df)} fournisseurs &nbsp;|&nbsp;
          {len(features)} variables &nbsp;|&nbsp; Pipeline IA 5 algorithmes
        </p>
      </div>
      <hr class='ia-sep'>

      <b style='font-size:1.05rem;color:#1F3864'>I. RÉSUMÉ EXÉCUTIF</b><br><br>
      {"Le portefeuille fournisseurs présente une situation préoccupante qui requiert une attention immédiate de la Direction des Achats et du Risk Management." if pct_rouge_s > 20 else "Le portefeuille fournisseurs révèle des signaux de vigilance qui méritent une action coordonnée dans les prochaines semaines." if pct_rouge_s > 10 else "Le portefeuille fournisseurs est dans un état globalement maîtrisé, avec un risque concentré sur une minorité identifiable d'entités."}
      <br><br>
      L'analyse a été conduite par un pipeline de machine learning non supervisé articulant
      cinq algorithmes complémentaires sur un portefeuille de <b>{len(df)} fournisseurs marocains</b>.
      Le score de risque composite moyen s'établit à <b>{score_100.mean():.1f}/100</b>
      (médiane : {np.median(score_100):.1f}/100, σ = {score_100.std():.1f}), avec
      <b>{n_vert} fournisseurs stables</b> ({pct_vert_s:.0f}%),
      <b>{n_orange} en surveillance renforcée</b> ({pct_orange_s:.0f}%) et
      <b>{n_rouge} en alerte critique</b> ({pct_rouge_s:.0f}%).
      <hr class='ia-sep'>

      <b style='font-size:1.05rem;color:#1F3864'>II. MÉTHODOLOGIE ET QUALITÉ DU PIPELINE ML</b><br><br>
      Le pipeline repose sur une architecture à cinq niveaux appliquée séquentiellement.
      La réduction dimensionnelle PCA ({X_sc.shape[1]}D → {n_pca}D) préserve
      <b>{pca.explained_variance_ratio_.cumsum()[-1]*100:.1f}%</b> de la variance totale,
      garantissant l'intégrité de l'information pour les étapes aval.
      La projection UMAP structure ensuite l'espace fournisseurs dans un repère à deux et trois dimensions,
      sur lequel HDBSCAN a identifié <b>{n_cl} cluster(s) cohérent(s)</b>
      avec {n_br} points de bruit ({n_br/len(df)*100:.1f}%).
      La qualité du clustering est
      {"excellente" if sil > 0.7 else "satisfaisante" if sil > 0.5 else "modérée" if sil > 0.25 else "insuffisante"}
      (Silhouette = {sil:.3f}, DBI = {dbi:.3f}).
      L'Isolation Forest a détecté <b>{n_anom} anomalies</b> ({n_anom/len(df)*100:.1f}%),
      et le VAE confirme ces détections avec une corrélation inter-algorithmes de <b>r = {corr_iv:.3f}</b>
      et une loss de reconstruction de <b>{vae_recon_loss:.4f}</b>.
      <hr class='ia-sep'>

      <b style='font-size:1.05rem;color:#1F3864'>III. EXPLICABILITÉ DE L'INTELLIGENCE ARTIFICIELLE (SHAP)</b><br><br>
      {"L'analyse SHAP décompose mathématiquement la contribution de chaque variable au score d'anomalie de chaque fournisseur. Cette approche garantit la transparence totale du modèle et en permet l'audit. Les trois variables les plus déterminantes à l'échelle du portefeuille sont : <b>" + shap_df.iloc[0]['Variable'] + "</b> (" + str(shap_df.iloc[0]['SHAP_pct']) + "%), <b>" + shap_df.iloc[1]['Variable'] + "</b> (" + str(shap_df.iloc[1]['SHAP_pct']) + "%) et <b>" + shap_df.iloc[2]['Variable'] + "</b> (" + str(shap_df.iloc[2]['SHAP_pct']) + "%). La variable <b>" + shap_df.iloc[0]['Variable'] + "</b> constitue le levier d'action prioritaire pour réduire le risque à l'échelle du portefeuille." if shap_df is not None else "L'analyse SHAP n'a pas été activée. Activez SHAP dans la barre latérale pour obtenir l'explicabilité complète."}
      <hr class='ia-sep'>

      <b style='font-size:1.05rem;color:#1F3864'>IV. RECOMMANDATIONS STRATÉGIQUES</b><br><br>
      {"<b>Priorité maximale</b> : avec " + f"{pct_rouge_s:.0f}%" + " du portefeuille en alerte rouge (" + str(n_rouge) + " fournisseurs), une cellule de crise doit être activée immédiatement. Chaque fournisseur rouge doit faire l'objet d'une revue individuelle dans les cinq jours ouvrés, avec identification systématique de sources alternatives." if pct_rouge_s > 20 else "<b>Priorité haute</b> : les " + str(n_rouge) + " fournisseurs en rouge (" + f"{pct_rouge_s:.0f}%" + ") requièrent une mobilisation des équipes Risk dans les deux semaines, avec planification d'audits terrain et exigence de plans d'amélioration formels." if pct_rouge_s > 10 else "<b>Surveillance standard</b> : avec seulement " + f"{pct_rouge_s:.0f}%" + " de fournisseurs critiques, le monitoring mensuel habituel suffit. Concentrer les ressources d'audit sur les fournisseurs orange."}
      {"<br><br><b>Recalibration ML recommandée</b> : la qualité du clustering est insuffisante (Silhouette faible ou DBI élevé). Ajuster les paramètres UMAP et HDBSCAN avant de communiquer les résultats." if sil < 0.25 or dbi > 2.5 else ""}
      {"<br><br><b>Audit ciblé</b> sur la variable critique <b>" + (shap_df.iloc[0]['Variable'] if shap_df is not None else "N/A") + "</b> : déployer un suivi renforcé et automatisé de cet indicateur pour l'ensemble du portefeuille." if shap_df is not None else ""}
      <hr class='ia-sep'>

      <b style='font-size:1.05rem;color:#1F3864'>V. LIMITES ET PRÉCAUTIONS MÉTHODOLOGIQUES</b><br><br>
      Ce pipeline repose sur des algorithmes de machine learning non supervisé.
      Les scores reflètent des déviations statistiques par rapport à la norme du portefeuille,
      et non un risque avéré au sens financier ou opérationnel.
      Tout score élevé doit déclencher une investigation humaine avant toute décision.
      La qualité des résultats est directement liée à la représentativité du dataset d'entrée,
      et les paramètres doivent être calibrés avec les experts métier.
    </div>""", unsafe_allow_html=True)

    # Téléchargement du rapport de synthèse en texte
    st.markdown("---")
    _syn_bytes = _synthese_txt.encode("utf-8")
    st.download_button(
        "⬇️ Télécharger le rapport de synthèse complet (.txt)",
        data=_syn_bytes,
        file_name=f"rapport_synthese_fournisseurs_{TODAY.replace('/', '-')}.txt",
        mime="text/plain",
        type="primary",
        use_container_width=True,
    )

st.markdown("---")
st.caption("Université Mohammed V — Rabat — FSJES Agdal · Master M.I.E.L · 2025–2026")
