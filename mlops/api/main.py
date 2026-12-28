"""KAN-29 : API de prediction de la qualite de l'air, avec les modeles champions du registre MLflow.

Lancement local, depuis la racine du depot :
    python -m uvicorn main:app --app-dir mlops/api --port 8000
Documentation interactive : http://localhost:8000/docs
"""
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import timedelta
from enum import Enum

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

import mesures
import schemas as s
from gestion import TACHES, Gestionnaire, ModeleIndisponible, predire, r
from preparation import MesuresInsuffisantes, preparer

journal = logging.getLogger("api")
Tache = Enum("Tache", {t: t for t in TACHES}, type=str)


def configurer_journal():
    if not journal.handlers:
        sortie = logging.StreamHandler()
        sortie.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s : %(message)s"))
        journal.addHandler(sortie)
        journal.setLevel(os.getenv("API_LOG_LEVEL", "INFO").upper())
        journal.propagate = False


@asynccontextmanager
async def cycle_de_vie(app):
    configurer_journal()
    # Le chargement se fait en arriere-plan : l'API repond tout de suite, meme si MLflow est arrete
    app.state.gestionnaire.surveiller(float(os.getenv("API_VERIFICATION_S", "30")))
    yield
    app.state.gestionnaire.arreter()


def erreur(statut, code, detail, problemes=None):
    contenu = {"erreur": code, "detail": detail} | ({"problemes": problemes} if problemes else {})
    return JSONResponse(contenu, status_code=statut)


def decrire(gestionnaire, tache):
    etat = gestionnaire.etat(tache)
    i, probleme = etat["infos"] or {}, etat["erreur"] or (None, None)
    return s.EtatModele(
        disponible=etat["modele"] is not None, model_name=r.MODELES[tache][0], model_version=i.get("version"),
        algorithme=i.get("model_type"), seuil_decision=i.get("threshold"), variables=i.get("variables"),
        run_id=i.get("run_id"), charge_le=etat["charge_le"], verifie_le=etat["verifie_le"],
        erreur=probleme[0], detail=probleme[1])


def prevoir(gestionnaire, station, historique, tache):
    """Etapes communes aux deux previsions. Renvoie (valeur, informations du modele, champs communs)."""
    modele, infos = gestionnaire.obtenir(tache)
    ligne, derniere = preparer(historique, infos["variables"])
    debut = time.perf_counter()
    valeur = predire(modele, ligne, tache)
    duree = (time.perf_counter() - debut) * 1000
    journal.info("prevision %s : %s version %s, valeur %.4f, inference %.1f ms",
                 tache, infos["model_name"], infos["version"], valeur, duree)
    return valeur, infos, {"station": station, "derniere_mesure": derniere,
                           "heure_prevue": derniere + timedelta(hours=1), "model_name": infos["model_name"],
                           "model_version": infos["version"], "temps_inference_ms": round(duree, 2)}


def repondre_pm25(gestionnaire, station, historique):
    valeur, _, commun = prevoir(gestionnaire, station, historique, "regression")
    niveau = "bon" if valeur <= 12 else "moyen" if valeur <= 35.4 else "mauvais"
    return {**commun, "pm25_prevu": round(valeur, 2), "niveau": niveau}


def creer_app(gestionnaire=None):
    app = FastAPI(title="API de prédiction TA13 - Qualité de l'air", version="1.0.0", lifespan=cycle_de_vie,
                  description="Prévisions à une heure (H+1) avec les modèles validés dans MLflow Model Registry.")
    app.state.gestionnaire = gestionnaire or Gestionnaire()
    indisponible = {503: {"model": s.Erreur, "description": "Aucun modèle validé n'est disponible"}}
    prevision = {**indisponible, 422: {"model": s.Erreur, "description": "Données invalides ou incomplètes"}}

    @app.middleware("http")
    async def journaliser(request: Request, suivant):
        debut = time.perf_counter()
        try:
            reponse = await suivant(request)
        except Exception:
            journal.exception("%s %s : erreur interne", request.method, request.url.path)
            reponse = erreur(500, "erreur_interne", "Erreur inattendue, voir le journal de l'API")
        niveau = logging.DEBUG if request.url.path == "/health" and reponse.status_code == 200 else logging.INFO
        journal.log(niveau, "%s %s -> %s en %.1f ms", request.method, request.url.path, reponse.status_code,
                    (time.perf_counter() - debut) * 1000)
        return reponse

    @app.exception_handler(RequestValidationError)
    async def donnees_invalides(_, exc):
        problemes = [{"champ": ".".join(map(str, x["loc"][1:])) or "corps", "message": x["msg"]} for x in exc.errors()]
        return erreur(422, "donnees_invalides", f"{len(problemes)} problème(s) dans la requête", problemes[:20])

    @app.exception_handler(MesuresInsuffisantes)
    async def mesures_insuffisantes(_, exc):
        return erreur(422, "mesures_insuffisantes", str(exc))

    @app.exception_handler(ModeleIndisponible)
    async def modele_indisponible(_, exc):
        return erreur(503, exc.code, exc.detail)

    @app.exception_handler(mesures.FluxIndisponible)
    async def flux_indisponible(_, exc):
        return erreur(503, "flux_indisponible", str(exc))

    @app.exception_handler(mesures.StationInconnue)
    async def station_inconnue(_, exc):
        return erreur(404, "station_inconnue", str(exc))

    @app.get("/health", tags=["État"], summary="L'API fonctionne", response_model=s.Sante)
    def health():
        return {"statut": "ok"}

    @app.get("/ready", tags=["État"], summary="Un modèle est prêt à prédire", response_model=s.Disponibilite,
             responses={503: {"model": s.Disponibilite, "description": "Pas de modèle disponible"}})
    def ready(response: Response, tache: Tache | None = None):
        """Sans paramètre : au moins un modèle est chargé. Avec `tache` : ce modèle précis est chargé."""
        modeles = {t: app.state.gestionnaire.etat(t)["modele"] is not None for t in TACHES}
        pret = modeles[tache.value] if tache else any(modeles.values())
        response.status_code = 200 if pret else 503
        return {"pret": pret, "modeles": modeles}

    @app.get("/model", tags=["Modèles"], summary="Modèles chargés et versions",
             response_model=dict[str, s.EtatModele])
    def model():
        return {t: decrire(app.state.gestionnaire, t) for t in TACHES}

    @app.post("/model/reload", tags=["Modèles"], summary="Relire tout de suite l'alias champion",
              response_model=s.Rechargement)
    def reload():
        """À appeler après une promotion ou un rollback. Sans appel, l'API s'aligne seule après quelques secondes."""
        change = {t: app.state.gestionnaire.actualiser(t) for t in TACHES}
        return {"change": change, "modeles": model()}

    @app.post("/predict", tags=["Prédictions"], summary="Anomalie ou Normal dans une heure",
              response_model=s.ReponseAnomalie, responses=prevision)
    def predict(requete: s.Requete):
        """Une anomalie est une PM2.5 supérieure à 35,4 µg/m³ une heure après la dernière mesure."""
        proba, infos, commun = prevoir(app.state.gestionnaire, requete.station, requete.historique(), "classification")
        return {**commun, "prediction": "Anomalie" if proba >= infos["threshold"] else "Normal",
                "probabilite_anomalie": proba, "seuil_decision": infos["threshold"]}

    @app.post("/predict/pm25", tags=["Prédictions"], summary="Concentration de PM2.5 dans une heure",
              response_model=s.ReponsePm25, responses=prevision)
    def predict_pm25(requete: s.Requete):
        return repondre_pm25(app.state.gestionnaire, requete.station, requete.historique())

    @app.get("/stations", tags=["Flux OpenAQ"], summary="Stations reçues par Kafka",
             response_model=list[s.Station], responses=indisponible)
    def stations():
        return mesures.stations()

    @app.get("/stations/{location_id}/pm25", tags=["Flux OpenAQ"],
             summary="PM2.5 dans une heure, d'après les dernières mesures reçues", response_model=s.ReponseStation,
             responses={**prevision, 404: {"model": s.Erreur, "description": "Station inconnue"}})
    def station_pm25(location_id: int):
        """Lit les dernières heures de la station dans PostgreSQL : il n'y a aucune donnée à envoyer."""
        nom, historique = mesures.historique(location_id)
        return {**repondre_pm25(app.state.gestionnaire, nom, historique), "pm25_actuel": historique[-1]["pm25"]}

    return app


app = creer_app()
