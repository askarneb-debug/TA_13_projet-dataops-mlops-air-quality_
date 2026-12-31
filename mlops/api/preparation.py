"""KAN-29 : calcule les variables du modele a partir des mesures horaires d'une station.

Memes regles que ml/prepare_data.py (KAN-25) : trous de 3 heures au plus combles par
interpolation, puis valeurs decalees et moyenne sur 24 heures. test_api.py verifie que
les deux calculs donnent le meme resultat.
"""
import pandas as pd

HISTORIQUE_MIN = 25  # l'heure actuelle et les 24 precedentes, pour pm25_lag24
MESURES = ["pm1", "pm25", "relativehumidity", "temperature"]


class MesuresInsuffisantes(ValueError):
    """L'historique recu ne permet pas de calculer toutes les variables."""


def preparer(mesures, variables):
    """Renvoie (ligne de variables, heure de la derniere mesure). `mesures` : liste de dictionnaires."""
    d = pd.DataFrame(mesures)
    d["datetime"] = pd.to_datetime(d["datetime"], utc=True)  # heure, jour et mois sont en UTC, comme dans KAN-25
    d = d.sort_values("datetime").reset_index(drop=True)

    if len(d) < HISTORIQUE_MIN:
        raise MesuresInsuffisantes(f"{len(d)} heures recues, il en faut au moins {HISTORIQUE_MIN}")
    if not (d["datetime"].diff().dropna() == pd.Timedelta(hours=1)).all():
        raise MesuresInsuffisantes("Les mesures doivent se suivre heure par heure, sans doublon ni heure absente. "
                                   "Pour une heure sans mesure, envoyer la ligne avec des valeurs null")
    d[MESURES] = d[MESURES].astype(float)
    vides = [c for c in MESURES if pd.isna(d[c].iloc[-1])]
    if vides:  # rien apres la derniere heure : une interpolation serait une invention
        raise MesuresInsuffisantes(f"La derniere heure doit etre complete, il manque : {', '.join(vides)}")

    d[MESURES] = d[MESURES].interpolate(limit=3)
    d["heure"], d["jour_semaine"], d["mois"] = d["datetime"].dt.hour, d["datetime"].dt.day_of_week, d["datetime"].dt.month
    for k in (1, 3, 24):
        d[f"pm25_lag{k}"] = d["pm25"].shift(k)
    d["pm25_moy24h"] = d["pm25"].rolling(24, min_periods=12).mean()

    ligne = d[variables].astype(float).tail(1)
    manquantes = [c for c in variables if ligne[c].isna().any()]
    if manquantes:
        raise MesuresInsuffisantes(f"Trop de mesures manquantes pour calculer : {', '.join(manquantes)}")
    return ligne, d["datetime"].iloc[-1].to_pydatetime()
