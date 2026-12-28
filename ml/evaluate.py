"""KAN-27 : evaluation et comparaison des modeles entraines dans KAN-26.

1. Recupere les modeles candidats dans MLflow et verifie qu'ils sont comparables.
2. Les compare tous sur la validation et choisit le candidat.
3. Evalue ce seul candidat, et la reference, sur le jeu de test.
4. Applique les conditions d'acceptation de config_kan27.json et enregistre tout dans MLflow.

Le jeu de test ne sert ni a choisir le modele ni a regler le seuil de decision : il
n'est ouvert qu'une fois le choix fait.

La tache « pipeline » (donnees PostgreSQL simulees) controle seulement que la chaine technique
fonctionne : son etiquette vient de seuils sur les memes variables, elle ne donne lieu a
aucune promotion.

Usage : python ml/evaluate.py [--tache classification|regression|pipeline|tout]
"""
import argparse
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             balanced_accuracy_score, f1_score, mean_absolute_error,
                             precision_recall_curve, precision_recall_fscore_support)

import train as t
import train_pipeline as tp
from train import DOSSIER, SELECTION, empreinte, mesurer, version_code

# Pour chaque tache : type de mesure, experiences MLflow, reference, sous-dossier de donnees
# et variables du modele
TACHES = {
    nom: {"genre": nom, "kan26": t.EXPERIENCES[nom], "kan27": f"kan27-evaluation-{nom}",
          "reference": "baseline_persistance", "dossier": "", "variables": t.FEATURES}
    for nom in ("classification", "regression")}
TACHES["pipeline"] = {"genre": "classification", "kan26": tp.EXPERIENCE, "kan27": "kan27-evaluation-pipeline",
                      "reference": "regle_pm2_5", "dossier": "pipeline", "variables": tp.FEATURES}
# Parametres qui doivent etre identiques pour que deux runs soient comparables
COMMUNS = ("tache", "cible", "graine", "sha256_train", "sha256_val", "lignes_train", "lignes_val")
# Du plus simple au plus complexe : a score egal, le plus simple est choisi
COULEURS = {"baseline_persistance": "#666666", "regle_pm2_5": "#666666", "regression_logistique": "#257de0",
            "regression_lineaire": "#257de0", "random_forest": "#f47230", "xgboost": "#00b894"}


# ---------------------------------------------------------------- recuperation et verifications
def lire_candidats(tache):
    """Dernier run termine de chaque modele de KAN-26 (reference comprise, essais exclus)."""
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(TACHES[tache]["kan26"])
    if exp is None:
        raise ValueError(f"Experience {TACHES[tache]['kan26']} absente : lancer d'abord l'entrainement (KAN-26)")
    runs = client.search_runs([exp.experiment_id], "tags.ticket = 'KAN-26' and attributes.status = 'FINISHED'",
                              order_by=["attributes.start_time DESC"], max_results=1000)
    candidats = {}
    for r in runs:
        if r.data.tags.get("candidat") in ("oui", "reference"):
            candidats.setdefault(r.data.params["model_name"], r)
    if TACHES[tache]["reference"] not in candidats or len(candidats) < 2:
        raise ValueError("Il faut la reference et au moins un modele entraine : relancer l'entrainement")
    return candidats


def lire_jeu(tache, chemin):
    """Lignes utilisables d'un jeu, avec les colonnes datetime et y (la verite a prevoir)."""
    if tache == "pipeline":
        d = pd.read_csv(chemin).rename(columns={"timestamp": "datetime"})
        d["datetime"] = pd.to_datetime(d["datetime"], format="ISO8601", utc=True)
        return d.assign(y=d[tp.CIBLE].astype(int))
    return t.charger(chemin)


def verifier_comparables(candidats, chemins):
    """Memes donnees, meme cible, meme graine pour tous, et fichiers locaux identiques."""
    for p in COMMUNS:
        valeurs = {nom: r.data.params.get(p) for nom, r in candidats.items()}
        if len(set(valeurs.values())) > 1:
            raise ValueError(f"Runs non comparables, '{p}' differe : {valeurs}. Relancer ml/train.py")
    params = next(iter(candidats.values())).data.params
    for jeu in ("train", "val"):
        if empreinte(chemins[jeu]) != params[f"sha256_{jeu}"]:
            raise ValueError(f"{jeu}.csv a change depuis l'entrainement : relancer ml/train.py")


def verifier_fuites(*jeux):
    """Chaque jeu commence apres la fin du precedent : aucune ligne commune possible."""
    for avant, apres in zip(jeux, jeux[1:]):
        if avant["datetime"].max() >= apres["datetime"].min():
            raise ValueError("Fuite de donnees : les jeux se chevauchent dans le temps")


# ---------------------------------------------------------------- mesures
def charger_modele(run, variables):
    """Recharge le modele du run, regle sur un seul coeur pour comparer les temps a egalite."""
    if run.data.tags["candidat"] == "reference":
        return None
    pipe = mlflow.sklearn.load_model(f"runs:/{run.info.run_id}/model")
    if set(pipe.feature_names_in_) != set(variables):
        raise ValueError(f"Fuite de donnees possible : variables inattendues {list(pipe.feature_names_in_)}")
    etape = pipe.steps[-1][1]
    if "n_jobs" in etape.get_params():
        etape.set_params(n_jobs=1)
    return pipe


def predire(modele, X, genre):
    """Score d'anomalie, ou PM2.5 prevu. Sans modele, la reference utilise la PM2.5 actuelle."""
    if modele is None:
        return X["pm25" if "pm25" in X else "pm2_5"].to_numpy()
    return modele.predict_proba(X)[:, 1] if genre == "classification" else modele.predict(X)


def mesurer_latence(modele, X, genre, n=200):
    """Temps de prevision : ligne par ligne (cas de l'API) et par lot."""
    lignes = [X.iloc[[i]] for i in np.linspace(0, len(X) - 1, n).astype(int)]
    for ligne in lignes[:20]:  # mise en route, non comptee
        predire(modele, ligne, genre)
    durees = []
    for ligne in lignes:
        debut = time.perf_counter()
        predire(modele, ligne, genre)
        durees.append((time.perf_counter() - debut) * 1000)
    debut = time.perf_counter()
    predire(modele, X, genre)
    lot = (time.perf_counter() - debut) * 1000 / len(X) * 1000
    return {"latence_mediane_ms": float(np.median(durees)), "latence_p95_ms": float(np.percentile(durees, 95)),
            "latence_lot_ms_1000_lignes": float(lot)}


def analyser(d, y, sortie, decision, seuil):
    """Erreurs et resultats par classe. `seuil` = None quand il n'y a pas de prevision a H+1.

    Un « debut d'episode » : normal maintenant, anomalie dans une heure. C'est le cas le
    plus utile a prevoir, et la reference « comme maintenant » le rate toujours.
    """
    pred, reel = np.asarray(sortie) >= decision, y.to_numpy() == 1
    fp, fn = pred & ~reel, ~pred & reel
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    mesures = {"faux_positifs": int(fp.sum()), "faux_negatifs": int(fn.sum()),
               "vrais_positifs": int((pred & reel).sum()), "vrais_negatifs": int((~pred & ~reel).sum()),
               "precision_normal": float(p[0]), "recall_normal": float(r[0]), "f1_normal": float(f[0]),
               "balanced_accuracy": float(balanced_accuracy_score(y, pred))}
    if seuil is not None:
        def part(masque, parmi):
            return float(masque[parmi].mean()) if parmi.any() else 0.0

        debut = reel & (d["pm25"].to_numpy() <= seuil)
        proche = np.abs(d["cible_pm25"].to_numpy() - seuil) <= 5
        mesures |= {"debuts_episode": int(debut.sum()), "rappel_debut_episode": part(pred, debut),
                    "rappel_episode_en_cours": part(pred, reel & ~debut),
                    "part_fp_proches_seuil": part(proche, fp), "part_fn_proches_seuil": part(proche, fn)}
    garder = [c for c in ("datetime", "location", "sensor_id", "pm25", "cible_pm25", *tp.FEATURES) if c in d]
    erreurs = d.loc[fp | fn, garder].copy()
    erreurs["score"], erreurs["erreur"] = np.asarray(sortie)[fp | fn], np.where(fp, "faux positif", "faux négatif")[fp | fn]
    return mesures, erreurs


def intervalle(genre, d, y, sortie, decision, sortie_ref, decision_ref, graine, n=500):
    """Intervalle a 95 % du gain sur la reference. On retire des journees entieres au
    hasard, car deux heures voisines se ressemblent trop pour compter comme independantes."""
    y, s, sr = np.asarray(y), np.asarray(sortie), np.asarray(sortie_ref)
    jours = list(d.groupby(d["datetime"].dt.date).indices.values())
    rng = np.random.default_rng(graine)
    gains = {"pr_auc": [], "f1_score": []} if genre == "classification" else {"mae": []}
    for _ in range(n):
        i = np.concatenate([jours[j] for j in rng.integers(len(jours), size=len(jours))])
        if genre == "regression":
            gains["mae"].append(mean_absolute_error(y[i], sr[i]) - mean_absolute_error(y[i], s[i]))
        elif y[i].any():
            gains["pr_auc"].append(average_precision_score(y[i], s[i]) - average_precision_score(y[i], sr[i]))
            gains["f1_score"].append(f1_score(y[i], s[i] >= decision, zero_division=0)
                                     - f1_score(y[i], sr[i] >= decision_ref, zero_division=0))
    return {f"gain_{k}_{nom}": float(np.percentile(v, q)) for k, v in gains.items()
            for nom, q in (("bas", 2.5), ("haut", 97.5))}


# ---------------------------------------------------------------- decisions
def conditions(genre, m, ref, criteres):
    """Conditions minimales d'acceptation, par rapport a la reference mesuree sur le meme jeu."""
    if genre == "classification":
        lignes = [("Gain de PR-AUC sur la référence", m["pr_auc"] - ref["pr_auc"], ">=", criteres["gain_min_pr_auc"]),
                  ("Gain de F1 sur la référence", m["f1_score"] - ref["f1_score"], ">=", criteres["gain_min_f1"]),
                  ("Rappel des anomalies", m["recall"], ">=", criteres["rappel_min"])]
    else:
        lignes = [("Baisse de MAE par rapport à la référence", ref["mae"] - m["mae"], ">=", criteres["gain_min_mae"]),
                  ("R²", m["r2"], ">=", criteres["r2_min"])]
    lignes.append(("Latence p95 (ms)", m["latence_p95_ms"], "<=", criteres["latence_max_ms"]))
    # 1e-9 : deux scores egaux peuvent differer d'un arrondi de l'ordinateur
    return [{"condition": nom, "valeur": round(float(v), 4) + 0.0, "exigence": f"{signe} {limite}",
             "respectee": bool(v >= limite - 1e-9 if signe == ">=" else v <= limite)}
            for nom, v, signe, limite in lignes]


def bat_champion(genre, nouveau, champion, criteres):
    """Le nouveau modele merite-t-il de remplacer celui deploye ? Pour KAN-28.

    Les deux dictionnaires doivent venir du meme jeu de donnees. Sans champion, seules
    les conditions minimales comptent. gain_min_champion evite de changer pour un hasard.
    """
    if champion is None:
        return True
    if genre == "classification":
        return bool(nouveau["pr_auc"] - champion["pr_auc"] >= criteres["gain_min_champion"]
                    and nouveau["f1_score"] >= champion["f1_score"])
    return bool(champion["mae"] - nouveau["mae"] >= criteres["gain_min_champion"])


# ---------------------------------------------------------------- figures
def figures(genre, titre, y, sorties, decisions, dossier, suffixe):
    """Une figure par question, avec les memes couleurs de modele partout."""
    def finir(fig, nom, texte):
        for axe in fig.axes:
            axe.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"{texte} ({titre})")
        fig.tight_layout()
        fig.savefig(dossier / f"{nom}_{suffixe}.png", dpi=130)
        plt.close(fig)

    if genre == "classification":
        fig, a = plt.subplots(figsize=(7, 5))
        for nom, s in sorties.items():
            p, r, _ = precision_recall_curve(y, s)
            a.plot(r, p, lw=2, color=COULEURS[nom], ls="--" if nom in ("baseline_persistance", "regle_pm2_5") else "-",
                   label=f"{nom} ({average_precision_score(y, s):.3f})")
        a.axhline(np.mean(y), color="#bbbbbb", lw=1, label=f"hasard ({np.mean(y):.3f})")
        a.set(xlabel="Rappel", ylabel="Précision", xlim=(0, 1), ylim=(0, 1.02))
        a.legend(title="Modèle (PR-AUC)", frameon=False)
        finir(fig, "courbes_precision_rappel", "Courbes précision-rappel")

        fig, axes = plt.subplots(1, len(sorties), figsize=(3.4 * len(sorties), 3.6), squeeze=False)
        for a, (nom, s) in zip(axes[0], sorties.items()):
            ConfusionMatrixDisplay.from_predictions(y, np.asarray(s) >= decisions[nom], cmap="Blues", ax=a,
                                                    display_labels=["normal", "anomalie"], colorbar=False)
            a.set(title=nom, xlabel="Prévu", ylabel="Réel")
        finir(fig, "matrices_confusion", "Matrices de confusion")
    else:
        fig, axes = plt.subplots(1, len(sorties), figsize=(4 * len(sorties), 4.2), squeeze=False,
                                 sharex=True, sharey=True)
        borne = float(max(np.max(y), *(np.max(s) for s in sorties.values())))
        for a, (nom, s) in zip(axes[0], sorties.items()):
            a.scatter(y, s, s=8, alpha=0.3, color=COULEURS[nom], linewidths=0)
            a.plot([0, borne], [0, borne], color="#191919", lw=1, ls="--")
            a.set(title=nom, xlabel="PM2.5 réel à H+1 (µg/m³)", ylabel="PM2.5 prévu (µg/m³)")
        finir(fig, "reel_et_prevu", "PM2.5 réel et prévu")


# ---------------------------------------------------------------- evaluation
def evaluer(tache="classification", dossier_donnees=DOSSIER / "data", fichier_config=DOSSIER / "config_kan27.json",
            tracking_uri=None, dossier_sortie=DOSSIER / "evaluation"):
    """Point d'entree, utilisable depuis Airflow. Renvoie un dictionnaire serialisable en JSON.

    f1_score, model_type, threshold et run_id sont les cles lues par MLflowRegistryOperator
    (KAN-22). « accepte » dit si le modele remplit toutes les conditions.
    """
    tac = TACHES[tache]
    genre, ref, variables = tac["genre"], tac["reference"], tac["variables"]
    criteres = json.loads(Path(fichier_config).read_text(encoding="utf-8"))[tache]
    mlflow.set_tracking_uri(tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    chemins = {j: Path(dossier_donnees) / tac["dossier"] / f"{j}.csv" for j in ("train", "val", "test")}
    sortie_dir = Path(dossier_sortie) / tache
    sortie_dir.mkdir(parents=True, exist_ok=True)
    for ancien in (*sortie_dir.glob("*.png"), *sortie_dir.glob("*.csv"), *sortie_dir.glob("*.json")):
        ancien.unlink()  # sinon une evaluation arretee avant le test garderait d'anciens resultats
    cle, sens = SELECTION[genre]

    runs = lire_candidats(tache)
    verifier_comparables(runs, chemins)
    train, val = lire_jeu(tache, chemins["train"]), lire_jeu(tache, chemins["val"])
    verifier_fuites(train, val)
    params_ref = runs[ref].data.params
    graine = int(params_ref["graine"])
    # Le seuil PM2.5 est relu dans les runs : meme definition d'une anomalie qu'a l'entrainement
    seuil = float(params_ref["cible"].split(">")[1]) if tache == "classification" else None
    modeles = {nom: charger_modele(r, variables) for nom, r in runs.items()}
    decisions = {nom: None if genre == "regression" else float(r.data.params["seuil_decision"]) if nom != ref
                 else tp.SEUIL_PM25 if tache == "pipeline" else float(np.nextafter(seuil, np.inf))
                 for nom, r in runs.items()}

    def mesurer_jeu(d, noms):
        X, y = d[variables].astype(float), d["y"] if "y" in d else t.cible(d, genre, seuil)
        sorties = {nom: predire(modeles[nom], X, genre) for nom in noms}
        res, erreurs = {}, []
        for nom, s in sorties.items():
            res[nom] = mesurer(genre, y, s, decisions[nom])
            if genre == "classification":
                extra, err = analyser(d, y, s, decisions[nom], seuil)
                res[nom] |= extra
                erreurs.append(err.assign(modele=nom))
        return X, y, sorties, res, pd.concat(erreurs) if erreurs else None

    # --- 1. validation : tous les modeles, puis choix
    Xv, yv, sorties_v, res_v, erreurs_v = mesurer_jeu(val, runs)
    X_train, y_train = train[variables].astype(float), train["y"] if "y" in train else t.cible(train, genre, seuil)
    for nom, r in runs.items():
        if abs(res_v[nom][cle] - r.data.metrics[cle]) > 1e-3:
            raise ValueError(f"{nom} : {cle} recalcule different de celui de KAN-26, modele ou donnees modifies")
        res_v[nom] |= mesurer_latence(modeles[nom], Xv, genre)
        res_v[nom]["training_time"] = r.data.metrics["training_time"]
        # Surapprentissage : le ROC-AUC ne depend pas du taux d'anomalies, qui change entre train et validation
        cle_ecart = "roc_auc" if genre == "classification" else "mae"
        res_v[nom][f"{cle_ecart}_train"] = mesurer(
            genre, y_train, predire(modeles[nom], X_train, genre), decisions[nom])[cle_ecart]
    controles = {nom: conditions(genre, m, res_v[ref], criteres)
                 for nom, m in res_v.items() if nom != ref}
    eligibles = [nom for nom in COULEURS if nom in controles and all(x["respectee"] for x in controles[nom])]
    choisi = sens(eligibles, key=lambda n: res_v[n][cle]) if eligibles else None

    tableau = pd.DataFrame(res_v).T.rename_axis("modele")
    tableau.to_csv(sortie_dir / "comparaison_validation.csv")
    pd.DataFrame([{"modele": n, **x} for n, c in controles.items() for x in c]).to_csv(
        sortie_dir / "conditions_validation.csv", index=False)
    figures(genre, "validation", yv, sorties_v, decisions, sortie_dir, "validation")
    if erreurs_v is not None:
        erreurs_v.to_csv(sortie_dir / "erreurs_validation.csv", index=False)
    colonnes = (["accuracy", "precision", "recall", "f1_score", "pr_auc", "faux_positifs", "faux_negatifs"]
                if genre == "classification" else ["mae", "rmse", "r2"])
    if seuil is not None:
        colonnes.append("rappel_debut_episode")
    print(f"\nValidation ({tache}, {len(val)} lignes) :")
    print(tableau[[*colonnes, "latence_p95_ms", "training_time"]].round(3).to_string())
    print(f"Modeles qui remplissent les conditions : {', '.join(eligibles) or 'aucun'}")

    # --- 2. test : seulement le modele choisi et la reference
    mlflow.set_experiment(tac["kan27"])
    resultat = {"tache": tache, "accepte": False, "model_type": choisi, "run_id": None, "model_uri": None,
                "threshold": None, "f1_score": None, "criteres": criteres,
                "conditions_validation": controles.get(choisi, controles)}
    res_t = {}
    if choisi:
        test = lire_jeu(tache, chemins["test"])
        verifier_fuites(train, val, test)
        sha_test = empreinte(chemins["test"])
        _, yt, sorties_t, res_t, erreurs_t = mesurer_jeu(test, [ref, choisi])
        for nom in res_t:
            res_t[nom] |= {k: v for k, v in res_v[nom].items() if k.startswith("latence")}
        if tache != "pipeline":  # 36 secondes de donnees : pas de journees a tirer
            res_t[choisi] |= intervalle(genre, test, yt, sorties_t[choisi], decisions[choisi],
                                        sorties_t[ref], decisions[ref], graine)
        controle_t = conditions(genre, res_t[choisi], res_t[ref], criteres)
        run_id = runs[choisi].info.run_id
        resultat |= {"accepte": tache != "pipeline" and all(x["respectee"] for x in controle_t), "run_id": run_id,
                     "model_uri": f"runs:/{run_id}/model", "threshold": decisions[choisi],
                     "f1_score": res_t[choisi].get("f1_score"), "conditions_test": controle_t,
                     "metriques_test": res_t[choisi], "reference_test": res_t[ref], "sha256_test": sha_test}
        pd.DataFrame(res_t).T.rename_axis("modele").to_csv(sortie_dir / "resultats_test.csv")
        figures(genre, "test", yt, sorties_t, decisions, sortie_dir, "test")
        if erreurs_t is not None:
            erreurs_t.to_csv(sortie_dir / "erreurs_test.csv", index=False)
        # Un jeu de test reutilise pour un autre modele n'est plus tout a fait independant
        autres = {r.data.params.get("run_kan26") for r in mlflow.search_runs(
            experiment_names=[tac["kan27"]], output_format="list",
            filter_string=f"params.sha256_test = '{sha_test}' and tags.jeu = 'test' "
                          f"and params.model_name != '{ref}'")} - {run_id, None}
        resultat["test_deja_utilise_par"] = len(autres)

        print(f"\nTest final ({len(test)} lignes) :")
        print(pd.DataFrame(res_t).T[colonnes].round(3).to_string())
        for x in controle_t:
            print(f"  [{'OK' if x['respectee'] else 'NON'}] {x['condition']} : {x['valeur']} (exige {x['exigence']})")
        if autres:
            print(f"  Attention : ce jeu de test a deja servi pour {len(autres)} autre(s) modele(s) entraine(s).")
    if tache == "pipeline":
        reussi = bool(choisi) and all(x["respectee"] for x in resultat["conditions_test"])
        resultat["controle_technique"] = "reussi" if reussi else "echoue"
        print(f"Controle technique {resultat['controle_technique']} (donnees simulees : jamais de promotion)\n")
    else:
        print(f"Decision : {choisi + ' accepte' if resultat['accepte'] else 'aucun modele accepte, pas de promotion'}\n")
    (sortie_dir / "candidat.json").write_text(json.dumps(resultat, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- 3. MLflow : un run principal, un run enfant par modele et par jeu
    tags = {"ticket": "KAN-27", "code_version": version_code()}
    with mlflow.start_run(run_name="comparaison") as parent:
        mlflow.set_tags({**tags, "accepte": "oui" if resultat["accepte"] else "non"})
        mlflow.log_params({"modele_choisi": choisi or "aucun", "critere_de_choix": f"{cle} sur la validation",
                           **criteres, **{p: params_ref[p] for p in COMMUNS}})
        mlflow.log_artifacts(str(sortie_dir))
        for jeu, res in (("validation", res_v), ("test", res_t)):
            for nom, m in res.items():
                with mlflow.start_run(run_name=f"{nom}-{jeu}", nested=True):
                    mlflow.set_tags({**tags, "jeu": jeu})
                    mlflow.log_params({"model_name": nom, "run_kan26": runs[nom].info.run_id})
                    if jeu == "test":
                        mlflow.log_param("sha256_test", resultat["sha256_test"])
                    if decisions[nom] is not None:
                        mlflow.log_param("seuil_decision", decisions[nom])
                    mlflow.log_metrics(m)
        resultat["run_evaluation"] = parent.info.run_id
    return resultat


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Evaluation et comparaison des modeles (KAN-27)")
    a.add_argument("--tache", choices=[*TACHES, "tout"], default="tout")
    a.add_argument("--donnees", default=DOSSIER / "data")
    a.add_argument("--config", default=DOSSIER / "config_kan27.json")
    args = a.parse_args()
    for nom in TACHES if args.tache == "tout" else [args.tache]:
        evaluer(nom, args.donnees, args.config)
