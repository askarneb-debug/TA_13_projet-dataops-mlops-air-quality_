"""KAN-28 : registre des modeles (MLflow Model Registry).

1. Enregistre le modele retenu par KAN-27 comme nouvelle version, alias « candidate ».
2. Verifie les conditions d'acceptation de KAN-27, puis compare au modele en service
   (alias « champion ») sur le meme jeu de test.
3. Promeut le candidat, ou le refuse. Le champion n'est jamais retire par un refus.
4. Permet le retour arriere vers une version qui a deja ete en service.

Chaque decision est un run de l'experience kan28-decisions.

Usage : python ml/registry.py verifier|enregistrer|promouvoir|auto|rollback|etat|historique|charger
"""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

import evaluate as e
import train as t
from train import DOSSIER, empreinte, mesurer, version_code

# Un modele enregistre par usage. Le premier nom est celui que l'operateur Airflow (KAN-22) cree deja.
MODELES = {
    "classification": ("air_quality_anomaly_detector",
                       "Risque d'anomalie de qualite de l'air dans une heure (PM2.5 au-dessus du seuil)."),
    "regression": ("air_quality_pm25_forecaster", "Concentration de PM2.5 prevue dans une heure, en ug/m3.")}
DECISIONS = "kan28-decisions"
CANDIDATE, CHAMPION = "candidate", "champion"
# Tag « statut » d'une version :
#   candidat -> champion -> archive (remplace par un meilleur) ou retire (rollback)
#   candidat -> refuse
DEJA_EN_SERVICE = ("archive", "retire")


class AucunChampion(LookupError):
    """Aucun modele valide n'est en service pour cette tache."""


# ---------------------------------------------------------------- lecture du registre
def connecter(tracking_uri=None):
    mlflow.set_tracking_uri(tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    return mlflow.MlflowClient()


def preparer(client, tache):
    """Cree le modele enregistre s'il n'existe pas encore, et renvoie son nom."""
    nom, description = MODELES[tache]
    if not client.search_registered_models(f"name = '{nom}'"):
        client.create_registered_model(nom)
    modele = client.get_registered_model(nom)
    if not modele.description:  # l'operateur Airflow a pu le creer sans description
        client.update_registered_model(nom, description)
        client.set_registered_model_tag(nom, "tache", tache)
        client.set_registered_model_tag(nom, "projet", "TA13")
    return nom


def versions(client, nom):
    """Toutes les versions, de la plus recente a la plus ancienne."""
    return sorted(client.search_model_versions(f"name = '{nom}'"), key=lambda v: -int(v.version))


def version_alias(client, nom, alias):
    """Version designee par un alias, ou None."""
    if not client.search_registered_models(f"name = '{nom}'"):
        return None
    numero = client.get_registered_model(nom).aliases.get(alias)
    return client.get_model_version(nom, str(numero)) if numero else None


def lire_evaluation(client, tache):
    """Resultat de la derniere evaluation KAN-27, lu dans MLflow (pas dans un fichier local)."""
    exp = client.get_experiment_by_name(e.TACHES[tache]["kan27"])
    runs = client.search_runs([exp.experiment_id], "tags.ticket = 'KAN-27' and tags.mlflow.runName = 'comparaison' "
                              "and attributes.status = 'FINISHED'",
                              order_by=["attributes.start_time DESC"], max_results=1) if exp else []
    if not runs:
        raise ValueError(f"Aucune evaluation KAN-27 pour {tache} : lancer d'abord python ml/evaluate.py")
    return lire_candidat(runs[0].info.run_id)


def lire_candidat(run_evaluation):
    return {**mlflow.artifacts.load_dict(f"runs:/{run_evaluation}/candidat.json"), "run_evaluation": run_evaluation}


# ---------------------------------------------------------------- chargement (FastAPI, KAN-29)
def _charger(version):
    modele = mlflow.sklearn.load_model(f"models:/{version.name}/{version.version}")
    etape = modele.steps[-1][1]
    if "n_jobs" in etape.get_params():
        etape.set_params(n_jobs=1)  # plus rapide pour une seule ligne, et reglage mesure dans KAN-27
    return modele


def charger(tache, version=None, tracking_uri=None):
    """Renvoie (modele, informations). Sans numero de version : le champion.

    Leve AucunChampion s'il n'y en a pas : l'API doit alors repondre « indisponible ».
    """
    client = connecter(tracking_uri)
    nom = MODELES[tache][0]
    # L'alias est lu une seule fois : le modele et ses informations viennent de la meme version
    v = client.get_model_version(nom, str(version)) if version else version_alias(client, nom, CHAMPION)
    if v is None:
        raise AucunChampion(f"{nom} : aucune version validee en service")
    modele = _charger(v)
    seuil = v.tags.get("seuil_decision")
    return modele, {"model_name": nom, "version": int(v.version), "statut": v.tags.get("statut"),
                    "model_type": v.tags.get("algorithme"), "threshold": float(seuil) if seuil else None,
                    "variables": list(modele.feature_names_in_), "run_id": v.run_id}


# ---------------------------------------------------------------- enregistrement
def enregistrer(client, tache, candidat):
    """Cree une version pour le modele retenu par KAN-27 et lui donne l'alias « candidate ».

    Relancer ne cree pas de doublon. Une version deja jugee garde sa decision, sauf un refus
    suivi d'une nouvelle evaluation KAN-27. Une version retiree ne revient que par un rollback.
    """
    if not candidat["run_id"]:
        raise ValueError(f"KAN-27 n'a retenu aucun modele pour {tache} : rien a enregistrer")
    nom, run = preparer(client, tache), client.get_run(candidat["run_id"])
    v = next((v for v in versions(client, nom) if v.run_id == candidat["run_id"]), None)
    if v is None:
        v = mlflow.register_model(candidat["model_uri"], nom)
    elif v.tags.get("statut") in ("champion", *DEJA_EN_SERVICE) or (
            v.tags.get("statut") == "refuse" and v.tags.get("run_evaluation") == candidat["run_evaluation"]):
        return v

    p = run.data.params
    tags = {"statut": "candidat", "validation": "en_attente", "algorithme": candidat["model_type"],
            "run_evaluation": candidat["run_evaluation"], "sha256_test": candidat["sha256_test"],
            **{k: p[k] for k in ("cible", "sha256_train", "sha256_val", "code_version") if k in p},
            **{f"test_{k}": round(candidat["metriques_test"][k], 4)
               for k in ("pr_auc", "f1_score", "precision", "recall", "mae", "rmse", "r2")
               if k in candidat["metriques_test"]}}
    if candidat["threshold"] is not None:
        tags["seuil_decision"] = repr(candidat["threshold"])
    for k, valeur in tags.items():
        client.set_model_version_tag(nom, v.version, k, str(valeur))
    client.update_model_version(nom, v.version, (
        f"{candidat['model_type']} ({tache}). Entrainement : run {v.run_id} (KAN-26). "
        f"Evaluation : run {candidat['run_evaluation']} (KAN-27).\n\nParametres : "
        + ", ".join(f"{k}={x}" for k, x in sorted(p.items()) if not k.startswith("sha256"))))
    client.set_registered_model_alias(nom, CANDIDATE, v.version)
    return client.get_model_version(nom, v.version)


# ---------------------------------------------------------------- validation
def mesurer_version(modele, seuil_decision, tache, client, run_id, chemin_test):
    """Metriques d'une version sur le jeu de test, avec la definition de la cible de son entrainement."""
    d = t.charger(chemin_test)
    seuil = (float(client.get_run(run_id).data.params["cible"].split(">")[1])
             if tache == "classification" else None)
    sortie = e.predire(modele, d[t.FEATURES].astype(float), tache)
    return mesurer(tache, t.cible(d, tache, seuil), sortie, seuil_decision)


def controler(client, tache, v, candidat, champion, criteres, chemin_test):
    """Liste des controles avant promotion. Une anomalie technique (donnees changees) arrete tout."""
    if empreinte(chemin_test) != candidat["sha256_test"]:
        raise ValueError("test.csv n'est pas celui de l'evaluation KAN-27 : relancer python ml/evaluate.py")
    info = mlflow.models.get_model_info(f"models:/{v.name}/{v.version}")
    modele = _charger(v)
    controles = [("Modèle accepté par KAN-27", bool(candidat["accepte"]), f"accepte = {candidat['accepte']}")]
    # Conditions recalculees avec les limites actuelles de config_kan27.json
    for jeu, lignes in (("validation", candidat["conditions_validation"]),
                        ("test", e.conditions(tache, candidat["metriques_test"], candidat["reference_test"], criteres))):
        controles += [(f"{x['condition']} ({jeu})", x["respectee"], f"{x['valeur']} (exige {x['exigence']})")
                      for x in lignes]
    signature = info.signature is not None and {c.name for c in info.signature.inputs} == set(t.FEATURES)
    controles.append(("Signature du modèle", signature, f"{len(t.FEATURES)} variables attendues"))
    controles.append(("Exemple d'entrée", info.saved_input_example_info is not None, "enregistré avec le modèle"))

    cle = t.SELECTION[tache][0]
    mesures = mesurer_version(modele, candidat["threshold"], tache, client, v.run_id, chemin_test)
    annonce = candidat["metriques_test"][cle]
    controles.append((f"{cle} retrouvée avec le modèle du registre", abs(mesures[cle] - annonce) <= 1e-3,
                      f"{mesures[cle]:.4f} (KAN-27 : {annonce:.4f})"))
    mesures_champion = None
    if champion is not None:
        seuil = champion.tags.get("seuil_decision")
        mesures_champion = mesurer_version(_charger(champion), float(seuil) if seuil else None, tache, client,
                                           champion.run_id, chemin_test)
        controles.append((f"Meilleur que le champion (version {champion.version})",
                          e.bat_champion(tache, mesures, mesures_champion, criteres),
                          f"{cle} {mesures[cle]:.4f} contre {mesures_champion[cle]:.4f}, "
                          f"gain minimal {criteres['gain_min_champion']}"))
    return ([{"controle": nom, "reussi": bool(ok), "detail": detail} for nom, ok, detail in controles],
            mesures, mesures_champion)


# ---------------------------------------------------------------- decisions
def journaliser(tache, decision, version, avant, apres, raison, **details):
    """Une decision = un run MLflow, conserve dans PostgreSQL."""
    mlflow.set_experiment(DECISIONS)
    with mlflow.start_run(run_name=f"{decision}-{tache}-v{version}") as run:
        mlflow.set_tags({"ticket": "KAN-28", "decision": decision, "tache": tache, "raison": raison[:4000],
                         "code_version": version_code()})
        mlflow.log_params({"modele": MODELES[tache][0], "version": version, "champion_avant": avant or "aucun",
                           "champion_apres": apres or "aucun"})
        for prefixe in ("candidat", "champion"):
            mlflow.log_metrics({f"{prefixe}_{k}": x for k, x in (details.get(f"mesures_{prefixe}") or {}).items()})
        mlflow.log_dict({"decision": decision, "tache": tache, "version": version, "champion_avant": avant,
                         "champion_apres": apres, "raison": raison, **details}, "decision.json")
    return run.info.run_id


def marquer(client, nom, version, **tags):
    tags["decision_le"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for k, valeur in tags.items():
        client.set_model_version_tag(nom, version, k, str(valeur))


def promouvoir(client, tache, dossier_donnees=DOSSIER / "data", fichier_config=DOSSIER / "config_kan27.json"):
    """Juge la version « candidate » : promotion si tous les controles reussissent, sinon refus."""
    nom = MODELES[tache][0]
    v, champion = version_alias(client, nom, CANDIDATE), version_alias(client, nom, CHAMPION)
    if v is None:
        raise ValueError(f"{nom} : aucune version candidate, lancer d'abord la commande enregistrer")
    criteres = json.loads(Path(fichier_config).read_text(encoding="utf-8"))[tache]
    controles, mesures, mesures_champion = controler(
        client, tache, v, lire_candidat(v.tags["run_evaluation"]), champion, criteres,
        Path(dossier_donnees) / "test.csv")
    echecs = [f"{c['controle']} : {c['detail']}" for c in controles if not c["reussi"]]
    avant = champion.version if champion else None
    promu = not echecs
    raison = "; ".join(echecs) or (f"Tous les controles sont reussis, remplace la version {avant}" if avant
                                   else "Tous les controles sont reussis, premiere mise en service")
    decision = "promotion" if promu else "refus"
    # La decision est ecrite avant de changer l'alias : aucun changement sans trace
    run = journaliser(tache, decision, v.version, avant, v.version if promu else avant, raison, controles=controles,
                      mesures_candidat=mesures, mesures_champion=mesures_champion)
    if promu:
        client.set_model_version_tag(nom, v.version, "champion_precedent", avant or "aucun")
        client.set_registered_model_alias(nom, CHAMPION, v.version)
        if champion:
            marquer(client, nom, avant, statut="archive")
    marquer(client, nom, v.version, statut="champion" if promu else "refuse",
            validation="reussie" if promu else "echouee", raison=raison[:4000], run_decision=run)
    client.delete_registered_model_alias(nom, CANDIDATE)
    return {"decision": decision, "version": int(v.version), "raison": raison, "controles": controles,
            "run_decision": run}


def rollback(client, tache, raison, version=None):
    """Remet en service une ancienne version : la precedente, ou celle demandee.

    Seule une version deja passee en service, donc deja validee, est acceptee.
    """
    nom = MODELES[tache][0]
    actuel = version_alias(client, nom, CHAMPION)
    if actuel is None:
        raise AucunChampion(f"{nom} : aucun champion, retour arriere impossible")
    version = str(version or actuel.tags.get("champion_precedent", "aucun"))
    if version == "aucun":
        raise ValueError(f"{nom} : la version {actuel.version} n'a pas de version precedente")
    cible = client.get_model_version(nom, version)
    if cible.tags.get("statut") not in DEJA_EN_SERVICE:
        raise ValueError(f"{nom} : la version {version} n'est pas une ancienne version validee "
                         f"(statut : {cible.tags.get('statut')})")
    _charger(cible)  # verifie que le modele est encore utilisable avant de basculer
    run = journaliser(tache, "rollback", version, actuel.version, version, raison)
    client.set_registered_model_alias(nom, CHAMPION, version)
    marquer(client, nom, version, statut="champion", raison=f"rollback : {raison}"[:4000], run_decision=run)
    marquer(client, nom, actuel.version, statut="retire", raison=f"rollback : {raison}"[:4000], run_decision=run)
    return {"decision": "rollback", "version": int(version), "version_retiree": int(actuel.version),
            "raison": raison, "run_decision": run}


# ---------------------------------------------------------------- Airflow
def traiter(tache="classification", dossier_donnees=DOSSIER / "data", fichier_config=DOSSIER / "config_kan27.json",
            tracking_uri=None):
    """Enregistre puis juge le dernier modele evalue. Point d'entree pour Airflow, sans danger si on le relance.

    Renvoie un dictionnaire serialisable en JSON. f1_score, model_type, threshold et run_id sont les
    cles lues par MLflowRegistryOperator (KAN-22) ; « promu » est la decision a suivre.
    """
    client = connecter(tracking_uri)
    candidat = lire_evaluation(client, tache)
    nom = MODELES[tache][0]
    resultat = {k: candidat[k] for k in ("tache", "accepte", "model_type", "run_id", "threshold", "f1_score")}
    resultat |= {"model_name": nom, "version": None, "decision": "aucune", "promu": False,
                 "raison": "KAN-27 n'a retenu aucun modele"}
    if candidat["run_id"]:
        v = enregistrer(client, tache, candidat)
        if v.tags["statut"] == "candidat":
            r = promouvoir(client, tache, dossier_donnees, fichier_config)
            resultat |= {k: r[k] for k in ("decision", "version", "raison", "controles", "run_decision")}
            resultat["promu"] = r["decision"] == "promotion"
        else:
            resultat |= {"version": int(v.version), "decision": "deja_jugee",
                         "raison": f"statut {v.tags['statut']} : {v.tags.get('raison', '')}"}
    champion = version_alias(client, nom, CHAMPION)
    return resultat | {"champion": int(champion.version) if champion else None}


# ---------------------------------------------------------------- commandes
def verifier(client):
    """Registre joignable, et artefacts des modeles de KAN-27 lisibles."""
    print(f"MLflow {mlflow.get_tracking_uri()} : {len(client.search_registered_models())} modele(s) enregistre(s)")
    for tache in MODELES:
        c = lire_evaluation(client, tache)
        if c["run_id"]:
            info = mlflow.models.get_model_info(c["model_uri"])
            mlflow.sklearn.load_model(c["model_uri"])
            print(f"  {tache} : {c['model_type']} charge, signature {'oui' if info.signature else 'NON'}, "
                  f"exemple {'oui' if info.saved_input_example_info else 'NON'}, "
                  f"accepte par KAN-27 : {'oui' if c['accepte'] else 'non'}")
        else:
            print(f"  {tache} : aucun modele retenu par KAN-27")


def etat(client):
    for nom, _ in MODELES.values():
        print(f"\n{nom}")
        if not client.search_registered_models(f"name = '{nom}'"):
            print("  pas encore cree")
            continue
        alias = {str(v): a for a, v in client.get_registered_model(nom).aliases.items()}
        lignes = [{"version": v.version, "alias": alias.get(str(v.version), "-"), "statut": v.tags.get("statut", "-"),
                   "validation": v.tags.get("validation", "-"), "algorithme": v.tags.get("algorithme", "-"),
                   "run": v.run_id} for v in versions(client, nom)]
        print(pd.DataFrame(lignes).to_string(index=False) if lignes else "  aucune version")
        if CHAMPION not in alias.values():
            print("  aucun champion en service")


def historique(client):
    exp = client.get_experiment_by_name(DECISIONS)
    runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"]) if exp else []
    if not runs:
        print("Aucune decision pour le moment")
    for r in runs:
        p, date = r.data.params, datetime.fromtimestamp(r.info.start_time / 1000)
        print(f"{date:%Y-%m-%d %H:%M}  {r.data.tags['decision']:<9}  {p['modele']} v{p['version']}  "
              f"champion {p['champion_avant']} -> {p['champion_apres']}\n    {r.data.tags['raison']}")


def afficher(r):
    for c in r.get("controles", []):
        print(f"  [{'OK' if c['reussi'] else 'NON'}] {c['controle']} : {c['detail']}")
    print(f"Decision : {r['decision']}, version {r['version']}\n  {r['raison']}\n")


def essayer_chargement(tache, version, dossier_donnees):
    """Charge le modele comme le fera l'API et prevoit la derniere ligne du jeu de test."""
    modele, infos = charger(tache, version, mlflow.get_tracking_uri())
    ligne = t.charger(Path(dossier_donnees) / "test.csv")[infos["variables"]].astype(float).tail(1)
    valeur = float(np.ravel(e.predire(modele, ligne, tache))[0])
    print(f"{infos['model_name']} version {infos['version']} ({infos['model_type']}, {infos['statut']}) chargee")
    print(f"  exemple de prevision : {valeur:.2f}"
          + (" ug/m3 de PM2.5 dans une heure" if tache == "regression" else " (score d'anomalie)"))


def principal(arguments=None):
    a = argparse.ArgumentParser(description="Registre des modeles (KAN-28)")
    a.add_argument("action", choices=["verifier", "enregistrer", "promouvoir", "auto", "rollback", "etat",
                                      "historique", "charger"])
    a.add_argument("--tache", choices=[*MODELES, "tout"], default="tout")
    a.add_argument("--version", type=int, help="pour rollback et charger")
    a.add_argument("--raison", help="obligatoire pour rollback")
    a.add_argument("--donnees", default=DOSSIER / "data")
    a.add_argument("--config", default=DOSSIER / "config_kan27.json")
    args = a.parse_args(arguments)
    if args.action in ("rollback", "charger") and args.tache == "tout":
        a.error(f"{args.action} : preciser --tache classification ou --tache regression")
    if args.action == "rollback" and not args.raison:
        a.error("rollback : preciser --raison \"...\"")

    client = connecter()
    if args.action in ("verifier", "etat", "historique"):
        {"verifier": verifier, "etat": etat, "historique": historique}[args.action](client)
        return
    for tache in MODELES if args.tache == "tout" else [args.tache]:
        print(f"--- {tache}")
        if args.action == "enregistrer":
            v = enregistrer(client, tache, lire_evaluation(client, tache))
            print(f"{v.name} version {v.version}, statut {v.tags['statut']}, run {v.run_id}")
        elif args.action == "promouvoir":
            if version_alias(client, MODELES[tache][0], CANDIDATE):
                afficher(promouvoir(client, tache, args.donnees, args.config))
            else:
                print("aucune version candidate en attente")
        elif args.action == "auto":
            afficher(traiter(tache, args.donnees, args.config))
        elif args.action == "rollback":
            afficher(rollback(client, tache, args.raison, args.version))
        else:
            essayer_chargement(tache, args.version, args.donnees)


if __name__ == "__main__":
    try:
        principal()
    except (ValueError, LookupError) as erreur:
        raise SystemExit(f"Arret : {erreur}")
