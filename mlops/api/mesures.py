"""KAN-29 : lit dans PostgreSQL les dernieres mesures du flux OpenAQ (voir mlops/flux)."""
import logging
import os
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import dotenv_values

from preparation import MESURES

journal = logging.getLogger("api.mesures")
FENETRE = 48  # heures lues : 25 suffisent, la marge permet de combler un petit trou au debut


class FluxIndisponible(RuntimeError):
    """PostgreSQL ne repond pas, ou le flux n'a jamais ete lance."""


class StationInconnue(LookupError):
    """Aucune mesure enregistree pour cette station."""


def interroger(requete, parametres=()):
    # Hors Docker, la configuration vient du fichier .env a la racine, absent de l'image
    env = {**dotenv_values(Path(__file__).resolve().parents[2] / ".env", encoding="utf-8-sig"), **os.environ}
    try:
        with psycopg.connect(host=env.get("POSTGRES_HOST") or "localhost", port=int(env.get("POSTGRES_PORT") or 5432),
                             dbname=env.get("POSTGRES_DB") or "air_quality",
                             user=env.get("POSTGRES_USER") or "air_quality_user",
                             password=env.get("POSTGRES_PASSWORD"), connect_timeout=5) as conn:
            return conn.execute(requete, parametres).fetchall()
    except psycopg.errors.UndefinedTable as erreur:
        raise FluxIndisponible("Aucune mesure : lancer d'abord mlops/flux/flux_openaq.py") from erreur
    except psycopg.Error as erreur:
        journal.warning("PostgreSQL : %s", str(erreur)[:300])
        raise FluxIndisponible(f"PostgreSQL ne repond pas correctement ({type(erreur).__name__})") from erreur


def stations():
    lignes = interroger("""SELECT location_id, MAX(station), COUNT(*), MAX(datetime)
                           FROM public.openaq_measurements GROUP BY location_id ORDER BY location_id""")
    return [dict(zip(("location_id", "station", "nombre_mesures", "derniere_mesure"), x)) for x in lignes]


def historique(location_id):
    """Renvoie (nom de la station, mesures heure par heure). Une heure absente devient une ligne vide."""
    lignes = interroger(f"""SELECT station, datetime, {", ".join(MESURES)} FROM public.openaq_measurements
                            WHERE location_id = %s ORDER BY datetime DESC LIMIT {FENETRE}""", (location_id,))
    if not lignes:
        raise StationInconnue(f"Aucune mesure pour la station {location_id}. Voir GET /stations")
    d = pd.DataFrame([x[1:] for x in lignes], columns=["datetime", *MESURES])
    d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
    fin = d["datetime"].max()
    d = d[d["datetime"] > fin - pd.Timedelta(hours=FENETRE)].set_index("datetime").sort_index()
    d = d.reindex(pd.date_range(d.index.min(), fin, freq="h", name="datetime"))
    return lignes[0][0], d.reset_index().to_dict("records")
