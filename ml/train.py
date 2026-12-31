"""KAN-26 : entrainement des modeles de qualite de l'air, avec suivi MLflow.

Deux objectifs, une heure a l'avance (H+1) :
- classification (prioritaire) : y aura-t-il une anomalie, c'est-a-dire PM2.5 > seuil ?
- regression (complementaire) : quelle sera la concentration de PM2.5 ?

Les hyperparametres sont choisis sur la validation. Le jeu de test n'est jamais
lu ici : il est reserve a l'evaluation finale (KAN-27).

Usage : python ml/train.py [--tache classification|regression|tout]
"""
import argparse
import hashlib
import importlib.util
import json
import logging
import os
import subprocess
import tempfile
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             f1_score, mean_absolute_error, precision_recall_curve,
                             precision_score, r2_score, recall_score, roc_auc_score,
                             root_mean_squared_error)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DOSSIER = Path(__file__).resolve().parent
FEATURES = ["pm1", "pm25", "relativehumidity", "temperature", "heure", "jour_semaine", "mois",
            "pm25_lag1", "pm25_lag3", "pm25_lag24", "pm25_moy24h"]
EXPERIENCES = {"classification": "kan26-classification", "regression": "kan26-regression"}
# Metrique qui departage les configurations, et sens de l'optimisation
SELECTION = {"classification": ("pr_auc", max), "regression": ("mae", min)}

# Messages sans consequence ici : C reste valide jusqu'a scikit-learn 1.13, et le
# format cloudpickle est un choix explicite (voir entrainer_famille).
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)
logging.getLogger("mlflow.sklearn").setLevel(logging.ERROR)


# ---------------------------------------------------------------- donnees
def charger(chemin):
    """Lit un jeu et ne garde que les lignes dont la cible est vraiment a H+1.

    prepare_data.py prend la ligne suivante comme cible. Quand le capteur s'est
    arrete, cette ligne peut etre des heures plus tard : on l'ecarte. La derniere
    ligne de chaque station est ecartee aussi, car sa cible appartient au jeu suivant.
    """
    d = pd.read_csv(chemin, parse_dates=["datetime"]).sort_values(["location_id", "datetime"])
    suivante = d.groupby("location_id")["datetime"].shift(-1)
    d = d[(suivante - d["datetime"]) == pd.Timedelta(hours=1)]
    return d.dropna(subset=FEATURES + ["cible_pm25"]).sort_values("datetime").reset_index(drop=True)


def cible(d, tache, seuil):
    return (d["cible_pm25"] > seuil).astype(int) if tache == "classification" else d["cible_pm25"]


def empreinte(chemin):
    return hashlib.sha256(Path(chemin).read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------- modeles
def construire(famille, tache, params, graine):
    """Renvoie un pipeline scikit-learn : la normalisation est apprise avec le modele, sur le train."""
    if famille == "regression_logistique":
        etapes = [("normalisation", StandardScaler()),
                  ("modele", LogisticRegression(max_iter=2000, random_state=graine, **params))]
    elif famille == "regression_lineaire":
        etapes = [("normalisation", StandardScaler()), ("modele", LinearRegression(**params))]
    elif famille == "random_forest":
        foret = RandomForestClassifier if tache == "classification" else RandomForestRegressor
        etapes = [("modele", foret(random_state=graine, n_jobs=-1, **params))]
    elif famille == "xgboost":
        from xgboost import XGBClassifier
        etapes = [("modele", XGBClassifier(random_state=graine, n_jobs=-1, eval_metric="aucpr", **params))]
    else:
        raise ValueError(f"Famille de modele inconnue : {famille}")
    return Pipeline(etapes)


def meilleur_seuil(y, proba):
    """Seuil de decision qui maximise le F1 sur les donnees fournies.

    On le place entre deux scores voisins : pose exactement sur un score, il pourrait
    changer d'avis pour un simple arrondi (une foret calcule en parallele).
    """
    p, r, s = precision_recall_curve(y, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    i = int(np.argmax(f1))
    dessous = s[i - 1] if i > 0 else 0.0
    return float((s[i] + dessous) / 2)


def mesurer(tache, y, sortie, decision=0.5):
    """Metriques de validation. `sortie` = score d'anomalie, ou PM2.5 prevu en regression."""
    if tache == "regression":
        return {"mae": float(mean_absolute_error(y, sortie)),
                "rmse": float(root_mean_squared_error(y, sortie)),
                "r2": float(r2_score(y, sortie))}
    pred = (np.asarray(sortie) >= decision).astype(int)
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1_score": float(f1_score(y, pred, zero_division=0)),
            "pr_auc": float(average_precision_score(y, sortie)),
            "roc_auc": float(roc_auc_score(y, sortie))}


# ---------------------------------------------------------------- artefacts
def graphique(tache, titre, y, sortie, decision, chemin):
    bleu, gris = "#257de0", "#666666"
    if tache == "classification":
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
        p, r, _ = precision_recall_curve(y, sortie)
        a.plot(r, p, color=bleu, lw=2)
        a.axhline(np.mean(y), color=gris, lw=1, ls="--")
        a.text(0.02, np.mean(y) + 0.02, "hasard", ha="left", color=gris)
        a.set(xlabel="Rappel", ylabel="Précision", xlim=(0, 1), ylim=(0, 1.02),
              title="Courbe précision-rappel")
        ConfusionMatrixDisplay.from_predictions(
            y, np.asarray(sortie) >= decision, display_labels=["normal", "anomalie"],
            cmap="Blues", colorbar=False, ax=b)
        b.set(xlabel="Prévu", ylabel="Réel", title="Matrice de confusion")
    else:
        fig, a = plt.subplots(figsize=(5.4, 5))
        borne = float(max(np.max(y), np.max(sortie)))
        a.scatter(y, sortie, s=8, alpha=0.3, color=bleu, linewidths=0)
        a.plot([0, borne], [0, borne], color=gris, lw=1, ls="--")
        a.set(xlabel="PM2.5 réel à H+1 (µg/m³)", ylabel="PM2.5 prévu (µg/m³)", title="Réel et prévu")
    for axe in fig.axes:
        axe.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{titre} (validation)")
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


def importance(pipeline, colonnes):
    m = pipeline.named_steps["modele"]
    valeurs = m.feature_importances_ if hasattr(m, "feature_importances_") else np.ravel(m.coef_)
    s = pd.Series(np.asarray(valeurs, dtype=float), index=colonnes, name="poids")
    return s.reindex(s.abs().sort_values(ascending=False).index)


def version_code():
    """Commit git courant, suivi de -modifie si des fichiers suivis ont change.

    Dans Airflow, il n'y a pas de depot git : une empreinte des scripts de ml/ identifie le code.
    """
    def git(*args):
        return subprocess.run(["git", *args], cwd=DOSSIER, capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        return git("rev-parse", "--short", "HEAD") + (
            "-modifie" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        contenu = b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in sorted(DOSSIER.glob("*.py")))
        return "scripts-" + hashlib.sha256(contenu).hexdigest()[:12]


# ---------------------------------------------------------------- entrainement
def entrainer_famille(famille, tache, grille, donnees, graine, communs):
    """Essaie chaque configuration (un run enfant chacune) puis enregistre la meilleure."""
    Xt, yt, Xv, yv = donnees
    cle, sens = SELECTION[tache]
    essais = []
    with mlflow.start_run(run_name=famille) as run:
        mlflow.set_tags({"ticket": "KAN-26", "candidat": "oui", "code_version": communs["code_version"]})
        for i, params in enumerate(ParameterGrid(grille), 1):
            debut = time.perf_counter()
            pipe = construire(famille, tache, params, graine).fit(Xt, yt)
            duree = time.perf_counter() - debut
            if tache == "classification":
                sortie = pipe.predict_proba(Xv)[:, 1]
                decision = meilleur_seuil(yv, sortie)
            else:
                sortie, decision = pipe.predict(Xv), None
            m = {**mesurer(tache, yv, sortie, decision), "training_time": duree}
            with mlflow.start_run(run_name=f"{famille}-essai{i}", nested=True):
                mlflow.set_tags({"ticket": "KAN-26", "candidat": "non"})
                mlflow.log_params({"model_name": famille, **params})
                mlflow.log_metrics(m)
            essais.append({"params": params, "metriques": m, "pipe": pipe, "sortie": sortie,
                           "decision": decision})

        top = sens(essais, key=lambda e: e["metriques"][cle])
        mlflow.log_params({"model_name": famille, **communs, **top["params"]})
        if top["decision"] is not None:
            mlflow.log_param("seuil_decision", top["decision"])
        mlflow.log_metrics(top["metriques"])
        with tempfile.TemporaryDirectory() as tmp:
            graphique(tache, famille, yv, top["sortie"], top["decision"], f"{tmp}/validation.png")
            importance(top["pipe"], Xt.columns).to_csv(f"{tmp}/importance_variables.csv")
            pd.DataFrame([{**e["params"], **e["metriques"]} for e in essais]).to_csv(
                f"{tmp}/essais.csv", index=False)
            mlflow.log_artifacts(tmp)
        # cloudpickle : format accepte pour scikit-learn et XGBoost. Ne charger que nos propres modeles.
        mlflow.sklearn.log_model(top["pipe"], name="model", serialization_format="cloudpickle",
                                 signature=infer_signature(Xt.head(), top["pipe"].predict(Xt.head())),
                                 input_example=Xt.head(2))
        return {"modele": famille, "run_id": run.info.run_id, "seuil_decision": top["decision"],
                "hyperparametres": top["params"], **top["metriques"]}


def reference(tache, seuil, donnees, communs, nom="baseline_persistance", colonne="pm25",
              regle="pm25(H+1) = pm25(H)"):
    """Modele de reference sans apprentissage. Par defaut : « dans une heure, ce sera comme maintenant »."""
    _, _, Xv, yv = donnees
    sortie = Xv[colonne].to_numpy()
    # Meme convention stricte (> seuil) que la cible
    decision = float(np.nextafter(seuil, np.inf))
    with mlflow.start_run(run_name=nom) as run:
        mlflow.set_tags({"ticket": "KAN-26", "candidat": "reference", "code_version": communs["code_version"]})
        m = {**mesurer(tache, yv, sortie, decision), "training_time": 0.0}
        mlflow.log_params({"model_name": nom, **communs, "regle": regle})
        mlflow.log_metrics(m)
        with tempfile.TemporaryDirectory() as tmp:
            graphique(tache, nom, yv, sortie, decision, f"{tmp}/validation.png")
            mlflow.log_artifacts(tmp)
        return {"modele": nom, "run_id": run.info.run_id, "seuil_decision": None,
                "hyperparametres": {}, **m}


def comparer(tache, grilles, donnees, graine, communs, ref):
    """Entraine chaque famille de modeles, affiche le tableau et renvoie le meilleur candidat."""
    resultats = [ref]
    for famille, grille in grilles.items():
        print(f"Entrainement : {famille}...")
        if famille == "xgboost" and importlib.util.find_spec("xgboost") is None:
            print("  ignore : xgboost n'est pas installe (pip install xgboost)")
            continue
        resultats.append(entrainer_famille(famille, tache, grille, donnees, graine, communs))

    cle, sens = SELECTION[tache]
    meilleur = sens(resultats[1:], key=lambda r: r[cle])
    colonnes = [c for c in ("precision", "recall", "f1_score", "pr_auc", "mae", "rmse", "r2") if c in meilleur]
    print(f"\nResultats sur la validation ({tache}) :")
    print(pd.DataFrame(resultats)[["modele", *colonnes]].round(3).to_string(index=False))
    print(f"Meilleur candidat selon {cle} : {meilleur['modele']}\n")
    return {"model_type": meilleur["modele"], "threshold": meilleur["seuil_decision"],
            "f1_score": meilleur.get("f1_score"), "run_id": meilleur["run_id"], "candidats": resultats}


def entrainer(tache="classification", dossier_donnees=DOSSIER / "data",
              fichier_config=DOSSIER / "config_kan26.json", tracking_uri=None):
    """Point d'entree, utilisable depuis Airflow. Renvoie un dictionnaire serialisable en JSON.

    Les cles model_type, threshold et f1_score sont celles que lit MLflowRegistryOperator (KAN-22).
    """
    config = json.loads(Path(fichier_config).read_text(encoding="utf-8"))
    graine, seuil = config["graine"], config["seuil_anomalie_pm25"]
    mlflow.set_tracking_uri(tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(EXPERIENCES[tache])

    chemins = {j: Path(dossier_donnees) / f"{j}.csv" for j in ("train", "val")}
    train, val = charger(chemins["train"]), charger(chemins["val"])
    if train["datetime"].max() >= val["datetime"].min():
        raise ValueError("Le train doit se terminer avant le debut de la validation")
    yt, yv = cible(train, tache, seuil), cible(val, tache, seuil)
    donnees = (train[FEATURES].astype(float), yt, val[FEATURES].astype(float), yv)
    communs = {"tache": tache, "cible": f"pm25 H+1 > {seuil}" if tache == "classification" else "pm25 H+1",
               "graine": graine, "lignes_train": len(train), "lignes_val": len(val),
               "sha256_train": empreinte(chemins["train"]), "sha256_val": empreinte(chemins["val"]),
               "code_version": version_code()}
    if tache == "classification":
        if yt.nunique() < 2 or yv.nunique() < 2:
            raise ValueError("Il faut des lignes normales et des anomalies dans le train et la validation")
        communs |= {"taux_anomalie_train": round(yt.mean(), 4), "taux_anomalie_val": round(yv.mean(), 4)}
        print(f"Anomalies : {yt.mean():.1%} du train, {yv.mean():.1%} de la validation")

    return comparer(tache, config[tache], donnees, graine, communs, reference(tache, seuil, donnees, communs))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Entrainement des modeles (KAN-26)")
    a.add_argument("--tache", choices=["classification", "regression", "tout"], default="tout")
    a.add_argument("--donnees", default=DOSSIER / "data")
    a.add_argument("--config", default=DOSSIER / "config_kan26.json")
    args = a.parse_args()
    for t in EXPERIENCES if args.tache == "tout" else [args.tache]:
        entrainer(t, args.donnees, args.config)
