"""KAN-29 : garde en memoire les modeles champions du registre MLflow (KAN-28).

- Un modele est charge une fois, pas a chaque requete. Seul l'alias « champion » est relu
  regulierement : une promotion ou un rollback est pris en compte sans redemarrer l'API.
- Sans champion valide, il n'y a pas de prevision. Aucun autre modele n'est utilise a la place.
- Si MLflow tombe en panne apres le chargement, le champion deja en memoire continue de servir.
"""
import logging
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

# Sans ces limites, une requete vers un MLflow arrete est retentee pendant plusieurs minutes
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
sys.path.append(str(Path(__file__).resolve().parents[2] / "ml"))

import mlflow
import numpy as np
import requests
from mlflow.exceptions import MlflowException

import evaluate as e
import registry as r
from train import FEATURES

journal = logging.getLogger("api.modeles")
TACHES = tuple(r.MODELES)


class ModeleIndisponible(RuntimeError):
    """Aucun modele utilisable pour cette tache. `code` dit pourquoi."""

    def __init__(self, code, detail):
        super().__init__(detail)
        self.code, self.detail = code, detail


class ModeleRefuse(ValueError):
    """La version en alias « champion » n'est pas validee, ou n'est pas compatible avec l'API."""


def controler(modele, infos):
    """Verifie qu'une version peut etre mise en service par l'API."""
    nom = f"{infos['model_name']} version {infos['version']}"
    if infos["statut"] != "champion":  # alias pose a la main dans MLflow, sans passer par registry.py
        raise ModeleRefuse(f"{nom} : statut « {infos['statut']} », cette version n'a pas ete validee par KAN-28")
    signature = mlflow.models.get_model_info(f"models:/{infos['model_name']}/{infos['version']}").signature
    if signature is None or signature.inputs is None:
        raise ModeleRefuse(f"{nom} : signature absente")
    ecart = {c.name for c in signature.inputs} ^ set(FEATURES) | set(infos["variables"]) ^ set(FEATURES)
    if ecart:
        raise ModeleRefuse(f"{nom} : variables incompatibles avec l'API : {', '.join(sorted(ecart))}")


class Gestionnaire:
    def __init__(self, tracking_uri=None):
        self.tracking_uri = tracking_uri
        self._etats = {t: {"modele": None, "infos": None, "charge_le": None, "verifie_le": None,
                           "erreur": ("non_charge", "Le modele n'a pas encore ete charge")} for t in TACHES}
        self._verrou = threading.Lock()  # une seule actualisation a la fois
        self._arret = threading.Event()

    # ------------------------------------------------------------ chargement
    def actualiser(self, tache):
        """Aligne la memoire sur l'alias champion. Renvoie True si le modele servi a change."""
        with self._verrou:
            avant = self._etats[tache]
            version = avant["infos"]["version"] if avant["infos"] else None
            etat = {**avant, "verifie_le": datetime.now(timezone.utc), "erreur": None}
            try:
                client = r.connecter(self.tracking_uri)
                champion = r.version_alias(client, r.MODELES[tache][0], r.CHAMPION)
                if champion is None or int(champion.version) != version:
                    modele, infos = r.charger(tache, tracking_uri=self.tracking_uri)
                    controler(modele, infos)
                    etat |= {"modele": modele, "infos": infos, "charge_le": etat["verifie_le"]}
            except r.AucunChampion as erreur:
                etat |= {"modele": None, "infos": None, "charge_le": None, "erreur": ("aucun_champion", str(erreur))}
            except ModeleRefuse as erreur:
                etat["erreur"] = ("modele_refuse", str(erreur))
            except (MlflowException, requests.RequestException, OSError) as erreur:
                etat["erreur"] = ("mlflow_indisponible", f"MLflow ne repond pas correctement ({type(erreur).__name__})")
                journal.warning("%s : %s", tache, str(erreur)[:300])
            except Exception as erreur:  # modele illisible : l'API doit rester debout
                etat["erreur"] = ("chargement_impossible", f"Le modele n'a pas pu etre charge ({type(erreur).__name__})")
                journal.exception("%s : chargement impossible", tache)
            self._etats[tache] = etat  # remplacement en une fois : une requete voit l'ancien etat ou le nouveau

        apres = etat["infos"]["version"] if etat["infos"] else None
        if apres != version:
            journal.info("%s : version %s -> %s", tache, version or "aucune", apres or "aucune")
        if etat["erreur"] and etat["erreur"] != avant["erreur"]:
            journal.warning("%s : %s", tache, etat["erreur"][1])
        return apres != version

    def surveiller(self, intervalle):
        """Lance la verification reguliere de l'alias, en arriere-plan."""
        def boucle():
            while True:
                for tache in TACHES:
                    self.actualiser(tache)
                if self._arret.wait(intervalle):
                    return
        threading.Thread(target=boucle, name="surveillance-registre", daemon=True).start()

    def arreter(self):
        self._arret.set()

    # ------------------------------------------------------------ utilisation
    def etat(self, tache):
        return self._etats[tache]

    def obtenir(self, tache):
        """Renvoie (modele, informations) de la meme version, ou leve ModeleIndisponible."""
        etat = self._etats[tache]
        if etat["modele"] is None:
            raise ModeleIndisponible(*etat["erreur"])
        return etat["modele"], etat["infos"]


def predire(modele, ligne, tache):
    """Score d'anomalie ou PM2.5 prevu, avec la fonction utilisee pour l'evaluation (KAN-27)."""
    valeur = float(np.ravel(e.predire(modele, ligne, tache))[0])
    if not np.isfinite(valeur):
        raise ValueError("Le modele a renvoye une valeur non numerique")
    return valeur
