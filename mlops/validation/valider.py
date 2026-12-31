"""KAN-30 : validation du cycle de vie Machine Learning, de la preparation des donnees a l'API.

Chaque controle est vraiment execute sur les services en marche. Trois resultats possibles :
OK, ECHEC, ou NON VERIFIE (il manque un service ou une execution : jamais compte comme une reussite).
Le modele en service n'est jamais modifie : promotion, refus et rollback sont testes avec un
registre d'essai, dans le meme serveur MLflow.

Usage, depuis la racine du depot : python mlops/validation/valider.py [--partie donnees registre ...]
Resultats : preuves/kan30/ (rapport.md, resultats.json) et experience MLflow kan30-validation.
"""
import argparse
import json
import logging
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(RACINE / "ml"), str(RACINE / "mlops" / "api")]
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import mlflow
import numpy as np
import pandas as pd
import requests
from dotenv import dotenv_values

import evaluate as e
import registry as r
import train as t
from gestion import Gestionnaire

ENV = dotenv_values(RACINE / ".env", encoding="utf-8-sig")
# 127.0.0.1 et pas localhost : sous Windows, localhost essaie d'abord IPv6 et perd 2 secondes par appel
MLFLOW = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
API = os.getenv("API_URL", "http://127.0.0.1:8000")
AIRFLOW = f"http://127.0.0.1:{ENV.get('AIRFLOW_WEB_PORT') or 8080}"
DAG = "ml_lifecycle"
DONNEES = RACINE / "ml" / "data"
SORTIE = RACINE / "preuves" / "kan30"
INSTANTANE = SORTIE / "instantane.json"
NOM_ESSAI = "essai_kan30_pm25_forecaster"
JEUX = ("train", "val", "test")


class NonVerifie(Exception):
    """Le controle n'a pas pu etre fait : service arrete, ou execution absente."""


RESULTATS = []


def noter(partie, controle, resultat, detail):
    RESULTATS.append({"partie": partie, "controle": controle, "resultat": resultat, "detail": str(detail)})
    print(f"  [{resultat}] {controle} : {detail}", flush=True)


def controler(partie, controle, fonction):
    """Execute un controle. La fonction renvoie (reussi, detail)."""
    try:
        reussi, detail = fonction()
        noter(partie, controle, "OK" if reussi else "ECHEC", detail)
    except NonVerifie as erreur:
        noter(partie, controle, "NON VERIFIE", erreur)
    except Exception as erreur:  # un controle qui plante est un echec, et les suivants continuent
        noter(partie, controle, "ECHEC", f"{type(erreur).__name__} : {str(erreur)[:200]}")


def postgres(requete):
    import psycopg
    with psycopg.connect(host="127.0.0.1", port=int(ENV.get("POSTGRES_PORT") or 5432),
                         dbname=ENV.get("POSTGRES_DB") or "air_quality", connect_timeout=5,
                         user=ENV.get("POSTGRES_USER") or "air_quality_user",
                         password=ENV.get("POSTGRES_PASSWORD")) as conn:
        return conn.execute(requete).fetchall()


def appeler_api(methode, chemin, **options):
    return requests.request(methode, f"{API}{chemin}", timeout=30, **options)


# ---------------------------------------------------------------- 1. infrastructure
def etat_memoire():
    """Ce que les volumes Docker doivent conserver apres un redemarrage."""
    client = r.connecter(MLFLOW)
    experiences = client.search_experiments()
    champion = r.version_alias(client, r.MODELES["regression"][0], r.CHAMPION)
    return {"experiences_mlflow": len(experiences),
            "runs_mlflow": sum(len(client.search_runs([x.experiment_id], max_results=5000)) for x in experiences),
            "versions_modeles": sum(len(r.versions(client, nom)) for nom, _ in r.MODELES.values()),
            "champion_pm25": int(champion.version) if champion else 0,
            "mesures_postgresql": postgres("SELECT COUNT(*) FROM public.air_quality_measurements")[0][0]}


def valider_infrastructure():
    p = "1. Infrastructure"

    def http(url, lire):
        def controle():
            reponse = requests.get(url, timeout=10)
            return lire(reponse), f"HTTP {reponse.status_code}"
        return controle

    controler(p, "MLflow répond", http(f"{MLFLOW}/health", lambda x: x.ok))
    controler(p, "API répond", http(f"{API}/health", lambda x: x.ok))
    controler(p, "Airflow répond, planificateur actif", http(
        f"{AIRFLOW}/health", lambda x: x.ok and x.json()["scheduler"]["status"] == "healthy"))

    def base():
        n = postgres("SELECT COUNT(*) FROM public.air_quality_measurements")[0][0]
        return n > 0, f"{n} mesures dans air_quality_measurements"
    controler(p, "PostgreSQL répond et contient les mesures", base)

    def kafka():
        from confluent_kafka.admin import AdminClient
        adresse = (ENV.get("KAFKA_BOOTSTRAP_SERVERS") or "localhost:9092").replace("localhost", "127.0.0.1")
        journal = logging.getLogger("kafka")
        journal.setLevel(logging.CRITICAL)
        topics = AdminClient({"bootstrap.servers": adresse}, logger=journal).list_topics(timeout=10).topics
        attendus = {ENV.get(f"KAFKA_TOPIC_{x.upper()}") or y for x, y in
                    (("raw", "raw_data"), ("processed", "processed_data"), ("anomalies", "anomalies"))}
        absents = attendus - set(topics)
        return not absents, f"topics absents : {sorted(absents)}" if absents else ", ".join(sorted(attendus))
    controler(p, "Kafka répond et contient les topics", kafka)

    def variables():
        exemple = [k for k in dotenv_values(RACINE / ".env.example", encoding="utf-8-sig") if "PASSWORD" in k
                   and not k.startswith("SMTP")]
        vides = [k for k in ("POSTGRES_DB", "POSTGRES_USER", *exemple) if not ENV.get(k)]
        return not vides, f"variables vides dans .env : {vides}" if vides else "variables obligatoires remplies"
    controler(p, "Variables d'environnement", variables)

    def memoire():
        maintenant = etat_memoire()
        if not INSTANTANE.exists():
            INSTANTANE.write_text(json.dumps(maintenant), encoding="utf-8")
            raise NonVerifie("état enregistré. Redémarrer les services, puis relancer --partie infrastructure")
        avant = json.loads(INSTANTANE.read_text(encoding="utf-8"))
        # MLflow repond aussi avec un volume vide : relire le modele prouve que les fichiers sont encore la
        r.charger("regression", tracking_uri=MLFLOW)
        perdus = [f"{k} : {avant[k]} -> {maintenant[k]}" for k in avant if maintenant[k] < avant[k]]
        INSTANTANE.write_text(json.dumps(maintenant), encoding="utf-8")
        return not perdus, "; ".join(perdus) or (
            f"rien de perdu depuis la validation précédente ({maintenant['runs_mlflow']} runs, "
            f"{maintenant['mesures_postgresql']} mesures, champion version {maintenant['champion_pm25']})")
    controler(p, "Volumes : données et modèles conservés", memoire)


# ---------------------------------------------------------------- 2. donnees
def repreparer(brut):
    """Relance ml/prepare_data.py dans un dossier temporaire, avec un MLflow local, et renvoie les trois jeux."""
    ancien_dossier, ancien_uri, fixer = Path.cwd(), mlflow.get_tracking_uri(), mlflow.set_tracking_uri
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        dossier = Path(tmp) / "ml" / "data"
        dossier.mkdir(parents=True)
        brut.to_csv(dossier / "openaq_maroc.csv", index=False)
        try:
            os.chdir(tmp)
            fixer(f"sqlite:///{(Path(tmp) / 'essai.db').as_posix()}")
            mlflow.set_tracking_uri = lambda *_: None  # le script vise le vrai MLflow : on l'en empeche
            with open(os.devnull, "w", encoding="utf-8") as muet:
                sortie, sys.stdout = sys.stdout, muet
                try:
                    runpy.run_path(str(RACINE / "ml" / "prepare_data.py"))
                finally:
                    sys.stdout = sortie
            return {j: pd.read_csv(dossier / f"{j}.csv", parse_dates=["datetime"]) for j in JEUX}
        finally:
            os.chdir(ancien_dossier)
            mlflow.set_tracking_uri = fixer
            mlflow.end_run()
            fixer(ancien_uri)


def valider_donnees():
    p = "2. Données"
    if not all((DONNEES / f"{j}.csv").exists() for j in JEUX):
        noter(p, "Jeux de données présents", "ECHEC", "lancer ml/download_openaq.py puis ml/prepare_data.py")
        return
    jeux = {j: pd.read_csv(DONNEES / f"{j}.csv", parse_dates=["datetime"]) for j in JEUX}

    def qualite():
        manquants = sum(int(d[t.FEATURES + ["cible_pm25"]].isna().sum().sum()) for d in jeux.values())
        doublons = sum(int(d.duplicated(["location_id", "datetime"]).sum()) for d in jeux.values())
        bornes = all(d["pm25"].between(0, 1000).all() and d["relativehumidity"].between(0, 100).all()
                     for d in jeux.values())
        lignes = sum(len(d) for d in jeux.values())
        return not manquants and not doublons and bornes, (
            f"{lignes} lignes, {manquants} valeur manquante, {doublons} doublon, "
            f"bornes {'respectées' if bornes else 'dépassées'}")
    controler(p, "Qualité et complétude", qualite)

    def separation():
        e.verifier_fuites(*jeux.values())
        n = [len(d) for d in jeux.values()]
        return True, f"train {n[0]}, validation {n[1]}, test {n[2]} lignes, dans l'ordre du temps, sans chevauchement"
    controler(p, "Séparation train / validation / test", separation)

    def etiquettes():
        faux = sum(int((pd.cut(d["cible_pm25"], [-1, 12, 35.4, 10000], labels=["bon", "moyen", "mauvais"])
                        .astype(str) != d["classe"].astype(str)).sum()) for d in jeux.values())
        taux = {j: f"{(t.charger(DONNEES / f'{j}.csv')['cible_pm25'] > 35.4).mean():.1%}" for j in JEUX}
        return faux == 0, f"{faux} étiquette incohérente. Anomalies : " + ", ".join(f"{j} {x}" for j, x in taux.items())
    controler(p, "Étiquettes d'anomalie (PM2.5 > 35,4 à H+1)", etiquettes)

    brut = pd.read_csv(DONNEES / "openaq_maroc.csv", parse_dates=["datetime"])

    def reproductible():
        refaits = repreparer(brut)
        ecarts = [j for j in JEUX if len(refaits[j]) != len(jeux[j]) or not np.allclose(
            refaits[j][t.FEATURES + ["cible_pm25"]], jeux[j][t.FEATURES + ["cible_pm25"]], rtol=1e-9)]
        return not ecarts, f"jeux différents : {ecarts}" if ecarts else "préparation relancée, trois jeux identiques"
    controler(p, "Préparation reproductible", reproductible)

    def fuite():
        # Si les variables n'utilisent que le passe, supprimer le futur ne doit rien changer avant la coupure
        coupure = brut["datetime"].quantile(0.5)
        def variables(jeux_):
            d = pd.concat(jeux_.values())
            return d[d["datetime"] < coupure].set_index(["location_id", "datetime"])[t.FEATURES].sort_index()
        complet, coupe = variables(jeux), variables(repreparer(brut[brut["datetime"] <= coupure]))
        communes = complet.index.intersection(coupe.index)
        identiques = np.allclose(complet.loc[communes], coupe.loc[communes], rtol=1e-9)
        return identiques and len(communes) > 0.99 * len(complet), (
            f"futur supprimé après le {coupure:%d/%m/%Y} : variables "
            f"{'identiques' if identiques else 'DIFFERENTES'} sur {len(communes)} lignes")
    controler(p, "Pas de fuite du futur dans les variables", fuite)


# ---------------------------------------------------------------- 3. entrainement
def dernieres_evaluations(client):
    return {tache: r.lire_evaluation(client, tache) for tache in r.MODELES}


def valider_entrainement():
    p, client = "3. Entraînement", r.connecter(MLFLOW)
    for tache in r.MODELES:
        def suivi(tache=tache):
            runs = e.lire_candidats(tache)
            for nom, run in runs.items():
                if not run.data.params or not run.data.metrics or not client.list_artifacts(run.info.run_id):
                    return False, f"{nom} : paramètres, métriques ou artefacts absents"
                e.charger_modele(run, t.FEATURES)
            return True, f"{', '.join(runs)} : paramètres, métriques, artefacts et modèles lisibles"
        controler(p, f"Suivi MLflow ({tache})", suivi)

        def tracabilite(tache=tache):
            runs = e.lire_candidats(tache)
            e.verifier_comparables(runs, {j: DONNEES / f"{j}.csv" for j in JEUX})
            q = next(iter(runs.values())).data.params
            return True, f"mêmes données pour tous (train {q['sha256_train']}), graine {q['graine']}, code {q['code_version']}"
        controler(p, f"Traçabilité des données ({tache})", tracabilite)

    def reproductible():
        run = e.lire_candidats("regression")["random_forest"]
        config = {k: int(run.data.params[k]) for k in ("n_estimators", "max_depth", "min_samples_leaf")}
        train, val = t.charger(DONNEES / "train.csv"), t.charger(DONNEES / "val.csv")
        modele = t.construire("random_forest", "regression", config, int(run.data.params["graine"]))
        modele.fit(train[t.FEATURES].astype(float), train["cible_pm25"])
        mae = t.mesurer("regression", val["cible_pm25"], modele.predict(val[t.FEATURES].astype(float)))["mae"]
        attendu = run.data.metrics["mae"]
        return abs(mae - attendu) <= 1e-3, f"modèle réentraîné : MAE {mae:.4f}, dans MLflow {attendu:.4f}"
    controler(p, "Entraînement reproductible (Random Forest, régression)", reproductible)


# ---------------------------------------------------------------- 4. evaluation
def valider_evaluation():
    p, client = "4. Évaluation", r.connecter(MLFLOW)
    evaluations = dernieres_evaluations(client)
    for tache, c in evaluations.items():
        def scores(tache=tache, c=c):
            if t.empreinte(DONNEES / "test.csv") != c["sha256_test"]:
                return False, "test.csv n'est pas celui de l'évaluation"
            modele, m = mlflow.sklearn.load_model(c["model_uri"]), c["metriques_test"]
            refait = r.mesurer_version(modele, c["threshold"], tache, client, c["run_id"], DONNEES / "test.csv")
            ecarts = [k for k in refait if abs(refait[k] - m[k]) > 1e-3]
            noms = (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1_score", "F1"),
                    ("pr_auc", "PR-AUC"), ("mae", "MAE"), ("rmse", "RMSE"), ("r2", "R²"))
            return not ecarts, f"scores différents : {ecarts}" if ecarts else (
                f"{c['model_type']} recalculé sur le test : " + ", ".join(f"{n} {m[k]:.3f}" for k, n in noms if k in m))
        controler(p, f"Scores ({tache})", scores)

        def decision(tache=tache, c=c):
            criteres = json.loads((RACINE / "ml" / "config_kan27.json").read_text(encoding="utf-8"))[tache]
            lignes = e.conditions(tache, c["metriques_test"], c["reference_test"], criteres)
            attendu = all(x["respectee"] for x in lignes)
            manque = [f"{x['condition']} {x['valeur']} (exige {x['exigence']})" for x in lignes if not x["respectee"]]
            return attendu == c["accepte"], (f"{c['model_type']} {'accepté' if c['accepte'] else 'refusé'}"
                                             + (f" : {'; '.join(manque)}" if manque else ", toutes les conditions remplies"))
        controler(p, f"Critères d'acceptation ({tache})", decision)

    def matrice():
        m = evaluations["classification"]["metriques_test"]
        vp, fp, fn, vn = (m[k] for k in ("vrais_positifs", "faux_positifs", "faux_negatifs", "vrais_negatifs"))
        juste = (abs(vp / (vp + fp) - m["precision"]) < 1e-9 and abs(vp / (vp + fn) - m["recall"]) < 1e-9
                 and abs((vp + vn) / (vp + fp + fn + vn) - m["accuracy"]) < 1e-9)
        return juste, f"{vp} anomalies trouvées, {fn} ratées, {fp} fausses alertes, {vn} heures normales reconnues"
    controler(p, "Matrice de confusion cohérente avec les scores", matrice)


# ---------------------------------------------------------------- 5. registre
@contextmanager
def registre_essai(client):
    """Noms d'essai pour le registre et les experiences : le vrai champion n'est jamais touche."""
    avant = r.MODELES, r.DECISIONS, dict(t.EXPERIENCES), {k: dict(v) for k, v in e.TACHES.items()}
    if client.search_registered_models(f"name = '{NOM_ESSAI}'"):
        client.delete_registered_model(NOM_ESSAI)  # cree par une validation precedente
    r.MODELES = {"regression": (NOM_ESSAI, "Essai de validation (KAN-30), jamais en service."),
                 "classification": (f"{NOM_ESSAI}_classification", "Essai de validation (KAN-30).")}
    r.DECISIONS = "kan30-essai-decisions"
    t.EXPERIENCES["regression"] = "kan30-essai-entrainement"
    e.TACHES["regression"] |= {"kan26": "kan30-essai-entrainement", "kan27": "kan30-essai-evaluation"}
    try:
        yield
    finally:
        r.MODELES, r.DECISIONS = avant[0], avant[1]
        t.EXPERIENCES.update(avant[2])
        e.TACHES.update(avant[3])


def cycle(dossier, **foret):
    """Entraine, evalue puis juge un modele. Renvoie la decision du registre."""
    config = {"graine": 42, "seuil_anomalie_pm25": 35.4,
              "regression": {"random_forest": {k: [v] for k, v in foret.items()}}}
    fichier = Path(dossier) / "config.json"
    fichier.write_text(json.dumps(config), encoding="utf-8")
    with open(os.devnull, "w", encoding="utf-8") as muet:
        sortie, sys.stdout = sys.stdout, muet
        try:
            t.entrainer("regression", DONNEES, fichier, MLFLOW)
            e.evaluer("regression", DONNEES, tracking_uri=MLFLOW, dossier_sortie=Path(dossier) / "evaluation")
            return r.traiter("regression", DONNEES, tracking_uri=MLFLOW)
        finally:
            sys.stdout = sortie


def valider_registre():
    p, client = "5. Registre", r.connecter(MLFLOW)
    nom = r.MODELES["regression"][0]

    def lien():
        v = r.version_alias(client, nom, r.CHAMPION)
        if v is None:
            return False, "aucun champion"
        run, evaluation = client.get_run(v.run_id), client.get_run(v.tags["run_evaluation"])
        juste = (v.tags["statut"], v.tags["validation"], evaluation.data.tags["accepte"]) == ("champion", "reussie", "oui")
        return juste, (f"{nom} version {v.version}, entraînement {run.info.run_id[:8]}, "
                       f"évaluation {evaluation.info.run_id[:8]}, décision {v.tags['run_decision'][:8]}")
    controler(p, "Champion relié à ses expériences", lien)

    def refuse():
        rejets = [v for v in r.versions(client, r.MODELES["classification"][0]) if v.tags.get("statut") == "refuse"]
        champion = r.version_alias(client, r.MODELES["classification"][0], r.CHAMPION)
        if not rejets:
            raise NonVerifie("aucune version refusée dans le vrai registre")
        return champion is None, f"version {rejets[0].version} refusée, aucun champion : {rejets[0].tags['raison'][:120]}"
    controler(p, "Modèle d'anomalie refusé, jamais en service", refuse)

    champion_reel = r.version_alias(client, nom, r.CHAMPION)
    with registre_essai(client), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        api = Gestionnaire(MLFLOW)  # le chargeur de l'API, sur le registre d'essai

        def etape(attendu, version_servie, **foret):
            def controle():
                x = cycle(tmp, **foret)
                api.actualiser("regression")
                servie = (api.etat("regression")["infos"] or {}).get("version")
                return x["decision"] == attendu and servie == version_servie, (
                    f"version {x['version']} : {x['decision']}, l'API sert la version {servie}. {x['raison'][:160]}")
            return controle

        controler(p, "Essai : premier modèle promu", etape("promotion", 1, n_estimators=30, max_depth=6, min_samples_leaf=20))
        controler(p, "Essai : modèle pas assez bon refusé, champion conservé",
                  etape("refus", 1, n_estimators=60, max_depth=16, min_samples_leaf=5))
        controler(p, "Essai : meilleur modèle promu, l'API le prend en compte",
                  etape("promotion", 3, n_estimators=200, max_depth=8, min_samples_leaf=20))

        def retour():
            x = r.rollback(client, "regression", "essai de validation KAN-30")
            api.actualiser("regression")
            servie = api.etat("regression")["infos"]["version"]
            return x["version"] == servie == 1, f"version {x['version_retiree']} retirée, l'API sert la version {servie}"
        controler(p, "Essai : rollback, l'API revient à l'ancienne version", retour)

        def traces():
            exp = client.get_experiment_by_name(r.DECISIONS)
            runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time DESC"], max_results=4)
            decisions = [x.data.tags["decision"] for x in reversed(runs)]
            return (decisions == ["promotion", "refus", "promotion", "rollback"] and all(x.data.tags["raison"] for x in runs),
                    f"{', '.join(decisions)}, chacune avec sa raison dans MLflow")
        controler(p, "Essai : chaque décision est tracée", traces)

    def intact():
        apres = r.version_alias(client, nom, r.CHAMPION)
        return champion_reel is not None and apres is not None and apres.version == champion_reel.version, (
            f"{nom} version {apres.version if apres else 'aucune'}")
    controler(p, "Le vrai champion n'a pas changé pendant l'essai", intact)


# ---------------------------------------------------------------- 6. Airflow
def valider_airflow():
    p, identifiants = "6. Airflow", (ENV.get("AIRFLOW_ADMIN_USER") or "admin", ENV.get("AIRFLOW_ADMIN_PASSWORD") or "")

    def lire(chemin, **parametres):
        try:
            reponse = requests.get(f"{AIRFLOW}/api/v1/{chemin}", auth=identifiants, params=parametres, timeout=20)
        except requests.ConnectionError:
            raise NonVerifie("Airflow est arrêté") from None
        if reponse.status_code == 404:
            raise NonVerifie(f"{chemin} absent d'Airflow")
        reponse.raise_for_status()
        return reponse.json()

    def executions():
        return lire(f"dags/{DAG}/dagRuns", order_by="-start_date", limit=100)["dag_runs"]

    def resultat(run):
        # Le retour d'une tache est du texte : le lire dans MLflow serait moins direct
        x = lire(f"dags/{DAG}/dagRuns/{run['dag_run_id']}/taskInstances/registre/xcomEntries/return_value")
        texte = x["value"] if isinstance(x["value"], str) else json.dumps(x["value"])
        return {k: (re.search(rf"['\"]{k}['\"]: ['\"]?([^,'\"}}]+)", texte) or [None, None])[1]
                for k in ("decision", "version", "champion", "model_name")}

    def chaine():
        reussis = [x for x in executions() if x["state"] == "success" and not x["conf"].get("essai")]
        if not reussis:
            raise NonVerifie(f"aucune exécution réussie de {DAG}")
        d = resultat(reussis[0])
        run = reussis[0]
        client = r.connecter(MLFLOW)
        debut = int(datetime.fromisoformat(run["start_date"]).timestamp() * 1000)
        fin = int(datetime.fromisoformat(run["end_date"]).timestamp() * 1000)
        tache = run["conf"].get("tache", "regression")
        exp = client.get_experiment_by_name(t.EXPERIENCES[tache])
        crees = client.search_runs([exp.experiment_id], f"tags.ticket = 'KAN-26' and attributes.start_time >= {debut} "
                                                        f"and attributes.start_time <= {fin}")
        return bool(crees), (f"{len(reussis)} exécution(s) réussie(s). Dernière ({tache}) : {len(crees)} runs MLflow créés, "
                             f"version {d['version']}, décision {d['decision']}, champion {d['champion']}")
    controler(p, "Entraînement et évaluation lancés par Airflow", chaine)

    def conditionnelle():
        decisions = {resultat(x)["decision"] for x in executions() if x["state"] == "success"}
        if not {"promotion", "refus"} <= decisions:
            raise NonVerifie(f"il faut une promotion et un refus, trouvé : {sorted(filter(None, decisions)) or 'rien'}")
        return True, "une promotion et un refus décidés dans Airflow"
    controler(p, "Promotion conditionnelle depuis Airflow", conditionnelle)

    def panne():
        echecs = [x for x in executions() if x["state"] == "failed"]
        if not echecs:
            raise NonVerifie("aucune exécution en échec : arrêter MLflow, lancer le DAG, puis redémarrer MLflow")
        numeros = ", ".join(f"'{x['dag_run_id']}'" for x in echecs)
        alertes = postgres(f"SELECT channel, status, task_id FROM airflow_alert_logs WHERE run_id IN ({numeros}) "
                           "ORDER BY id DESC LIMIT 2")
        return bool(alertes), "alertes enregistrées : " + ", ".join(
            f"{c.split(':')[0]} {s} (tâche {x})" for c, s, x in alertes) if alertes else "échec sans alerte enregistrée"
    controler(p, "Échec détecté et alerte enregistrée", panne)

    def operateur():
        client = r.connecter(MLFLOW)
        exp = client.get_experiment_by_name("ta13_air_quality_airflow")
        runs = client.search_runs([exp.experiment_id], "attributes.status = 'FINISHED'") if exp else []
        if not runs:
            raise NonVerifie("aucun run termine du DAG air_quality_daily_pipeline dans MLflow")
        return True, f"{len(runs)} run(s) MLflow complets écrits par MLflowRegistryOperator"
    controler(p, "Opérateur KAN-22 relié à MLflow", operateur)


# ---------------------------------------------------------------- 7. API
def valider_api():
    p = "7. API"
    exemple = json.loads((RACINE / "mlops/api/exemples/requete.json").read_text(encoding="utf-8"))
    invalide = json.loads((RACINE / "mlops/api/exemples/requete_invalide.json").read_text(encoding="utf-8"))
    client = r.connecter(MLFLOW)

    def version():
        champion = r.version_alias(client, r.MODELES["regression"][0], r.CHAMPION)
        servi = appeler_api("GET", "/model").json()["regression"]
        pret = appeler_api("GET", "/ready", params={"tache": "regression"}).status_code
        return pret == 200 and servi["model_version"] == int(champion.version), (
            f"/ready {pret}, version {servi['model_version']} chargée, champion {champion.version}")
    controler(p, "Champion du registre chargé", version)

    def coherente():
        from preparation import preparer
        reponse = appeler_api("POST", "/predict/pm25", json=exemple)
        recu = reponse.json()
        modele, infos = r.charger("regression", tracking_uri=MLFLOW)
        import schemas
        ligne, _ = preparer(schemas.Requete(**exemple).historique(), infos["variables"])
        attendu = float(np.ravel(e.predire(modele, ligne, "regression"))[0])
        return abs(attendu - recu["pm25_prevu"]) < 0.01 and recu["model_version"] == infos["version"], (
            f"API {recu['pm25_prevu']} µg/m³, modèle appelé directement {attendu:.2f}, version {recu['model_version']}")
    controler(p, "Prédiction identique à celle du modèle", coherente)

    def refusee():
        reponse = appeler_api("POST", "/predict/pm25", json=invalide)
        return reponse.status_code == 422, f"HTTP {reponse.status_code}, {reponse.json().get('detail')}"
    controler(p, "Données invalides refusées", refusee)

    def sans_modele():
        champion = r.version_alias(client, r.MODELES["classification"][0], r.CHAMPION)
        reponse = appeler_api("POST", "/predict", json=exemple)
        attendu = 200 if champion else 503
        return reponse.status_code == attendu, f"HTTP {reponse.status_code}, {reponse.json().get('erreur', 'prédiction faite')}"
    controler(p, "Anomalie : pas de réponse sans modèle validé", sans_modele)

    def latence():
        session, durees = requests.Session(), []
        for i in range(60):
            debut = time.perf_counter()
            session.post(f"{API}/predict/pm25", json=exemple, timeout=30).raise_for_status()
            if i >= 10:  # mise en route, non comptee
                durees.append((time.perf_counter() - debut) * 1000)
        mediane, p95 = np.percentile(durees, [50, 95])
        return p95 <= 500, f"médiane {mediane:.0f} ms, p95 {p95:.0f} ms sur {len(durees)} requêtes (limite 500 ms)"
    controler(p, "Temps de réponse", latence)

    def panne():
        absent = Gestionnaire("http://127.0.0.1:9")  # port ferme : comme un MLflow arrete au demarrage
        absent.actualiser("regression")
        code_sans = absent.etat("regression")["erreur"][0]
        charge = Gestionnaire(MLFLOW)
        charge.actualiser("regression")
        charge.tracking_uri = "http://127.0.0.1:9"  # MLflow tombe apres le chargement
        charge.actualiser("regression")
        toujours = charge.etat("regression")["modele"] is not None
        mlflow.set_tracking_uri(MLFLOW)
        return code_sans == "mlflow_indisponible" and toujours, (
            f"au démarrage : {code_sans} ; après chargement : le champion {'reste' if toujours else 'NE RESTE PAS'} en service")
    controler(p, "Panne de MLflow gérée", panne)


# ---------------------------------------------------------------- 8. global
NOMS_SECRETS = "PASSWORD|SECRET|TOKEN|KEY|WEBHOOK"
CLES_CONNUES = re.compile(r"hooks\.slack\.com/services/T\w+/B\w+/\w+|AKIA[0-9A-Z]{16}|gh[pousr]_\w{30,}|"
                          r"-----BEGIN [A-Z ]*PRIVATE KEY")


def contient_secret(texte, valeurs):
    """Un mot de passe des fichiers .env, ou une cle de forme connue, est-il ecrit dans ce texte ?

    Un mot de passe fait seulement de lettres (« mlflow ») est aussi un mot courant : il ne compte que
    s'il est donne comme valeur, apres un nom de mot de passe ou dans une adresse de connexion.
    """
    def present(v):
        if not v.isalpha():
            return v in texte
        v = re.escape(v)
        return re.search(rf"(?i:{NOMS_SECRETS})\w*[\"']?\s*[=:]\s*[\"']?{v}(?![\w.-])|://[^\s:/@]+:{v}@", texte)
    return bool(CLES_CONNUES.search(texte)) or any(present(v) for v in valeurs)


def valider_global():
    p = "8. Global"

    def bout_en_bout():
        stations = appeler_api("GET", "/stations")
        if stations.status_code != 200:
            raise NonVerifie("flux OpenAQ absent : lancer mlops/flux/flux_openaq.py")
        x = [appeler_api("GET", f"/stations/{s['location_id']}/pm25") for s in stations.json()]
        bons = [y.json() for y in x if y.status_code == 200]
        return len(bons) == len(x) > 0, "Kafka, PostgreSQL, modèle, API : " + ", ".join(
            f"{y['station'].split('-')[0]} {y['pm25_prevu']} µg/m³" for y in bons)
    controler(p, "De la mesure Kafka à la prévision de l'API", bout_en_bout)

    def tableaux():
        client = r.connecter(MLFLOW)
        exp = client.get_experiment_by_name("kan27-evaluation-classification")
        runs = [x for x in client.search_runs([exp.experiment_id]) if "f1_score" in x.data.metrics]
        return bool(runs), f"{len(runs)} évaluations avec accuracy, precision, recall et F1 dans MLflow (KAN-34)"
    controler(p, "Résultats disponibles pour les tableaux de bord", tableaux)

    def secrets():
        if not shutil.which("git"):
            raise NonVerifie("git introuvable")
        secrets_locaux = {k: v for f in (RACINE / ".env", RACINE / "mlops" / ".env")
                          for k, v in dotenv_values(f, encoding="utf-8-sig").items()
                          if v and len(v) >= 6 and v != "changeme" and re.search(NOMS_SECRETS, k)}
        # Fichiers suivis par git, et nouveaux fichiers qui seraient ajoutes
        fichiers = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=RACINE,
                                  capture_output=True, text=True, encoding="utf-8", check=True).stdout.split("\0")
        fichiers = [f for f in fichiers if f and (RACINE / f).is_file()]
        trouves = []
        for f in fichiers:
            texte = (RACINE / f).read_text(encoding="utf-8", errors="ignore")
            if contient_secret(texte, secrets_locaux.values()):
                trouves.append(f)  # le nom du fichier seulement, jamais la valeur
        env = [f for f in fichiers if Path(f).name == ".env"]
        simples = [k for k, v in secrets_locaux.items() if v.isalpha()]
        return not trouves and not env, f"à vérifier : {trouves + env}" if trouves or env else (
            f"{len(fichiers)} fichiers lus, aucun mot de passe des fichiers .env ni clé connue"
            + (f". Mot de passe trop simple dans .env : {', '.join(simples)}" if simples else ""))
    controler(p, "Aucun secret dans le dépôt", secrets)


# ---------------------------------------------------------------- rapport
PARTIES = {"infrastructure": valider_infrastructure, "donnees": valider_donnees, "entrainement": valider_entrainement,
           "evaluation": valider_evaluation, "registre": valider_registre, "airflow": valider_airflow,
           "api": valider_api, "global": valider_global}


def compter():
    return {k: sum(x["resultat"] == k for x in RESULTATS) for k in ("OK", "ECHEC", "NON VERIFIE")}


def rediger(parties, duree):
    n = compter()
    lignes = ["# Validation du cycle de vie Machine Learning (KAN-30)", "",
              f"Exécutée le {datetime.now():%d/%m/%Y à %H:%M}, code {t.version_code()}, en {duree:.0f} s.", "",
              f"**{n['OK']} contrôles réussis, {n['ECHEC']} échec(s), {n['NON VERIFIE']} non vérifié(s).**"]
    if len(parties) < len(PARTIES):
        lignes.append(f"\nValidation partielle : {', '.join(parties)}.")
    partie = None
    for x in RESULTATS:
        if x["partie"] != partie:
            partie = x["partie"]
            lignes += ["", f"## {partie}", "", "| Contrôle | Résultat | Détail |", "|---|---|---|"]
        lignes.append(f"| {x['controle']} | {x['resultat'].replace('VERIFIE', 'VÉRIFIÉ').replace('ECHEC', 'ÉCHEC')} "
                      f"| {x['detail'].replace('|', '/')} |")
    return "\n".join(lignes) + "\n"


def principal(arguments=None):
    a = argparse.ArgumentParser(description="Validation du cycle de vie Machine Learning (KAN-30)")
    a.add_argument("--partie", nargs="+", choices=PARTIES, default=list(PARTIES))
    parties = a.parse_args(arguments).partie
    SORTIE.mkdir(parents=True, exist_ok=True)
    debut = time.perf_counter()
    for nom in parties:
        print(f"\n{nom.upper()}", flush=True)
        try:
            PARTIES[nom]()
        except Exception as erreur:  # par exemple MLflow arrete : les autres parties continuent
            noter(nom, "Partie interrompue", "ECHEC", f"{type(erreur).__name__} : {str(erreur)[:200]}")

    suffixe = "" if len(parties) == len(PARTIES) else "_partiel"
    rapport, resultats = SORTIE / f"rapport{suffixe}.md", SORTIE / f"resultats{suffixe}.json"
    rapport.write_text(rediger(parties, time.perf_counter() - debut), encoding="utf-8")
    resultats.write_text(json.dumps({"date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                     "resultats": RESULTATS}, indent=2, ensure_ascii=False), encoding="utf-8")
    n = compter()
    print(f"\n{n['OK']} OK, {n['ECHEC']} ECHEC, {n['NON VERIFIE']} NON VERIFIE\nRapport : {rapport}")
    try:
        r.connecter(MLFLOW)
        mlflow.set_experiment("kan30-validation")
        with mlflow.start_run(run_name="validation" + suffixe):
            mlflow.set_tags({"ticket": "KAN-30", "code_version": t.version_code()})
            mlflow.log_metrics({"controles_ok": n["OK"], "controles_echec": n["ECHEC"],
                                "controles_non_verifies": n["NON VERIFIE"]})
            mlflow.log_artifact(str(rapport))
            mlflow.log_artifact(str(resultats))
    except Exception as erreur:
        print(f"Rapport non envoye a MLflow ({type(erreur).__name__})")
    return 1 if n["ECHEC"] else 0


if __name__ == "__main__":
    logging.getLogger("mlflow").setLevel(logging.ERROR)
    logging.getLogger("api").setLevel(logging.CRITICAL)  # la panne simulee est attendue
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(principal())
