"""KAN-26 : entrainement sur les donnees PostgreSQL du pipeline (Kafka -> Spark -> PostgreSQL).

Lit public.air_quality_measurements (KAN-15), decoupe les mesures dans l'ordre du temps
(70/15/15), puis entraine des classifieurs qui reproduisent l'etiquette is_anomaly de KAN-13.

Les etiquettes viennent de seuils appliques aux memes polluants : le score mesure l'accord
avec ces regles, pas la detection d'anomalies reelles. La prevision a H+1 reste faite sur
OpenAQ (ml/train.py), car le simulateur tire chaque mesure au hasard, sans lien avec la precedente.

Usage : python ml/train_pipeline.py      (connexion lue dans .env a la racine du depot)
"""
import argparse
import json
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

import train as t

FEATURES = ["pm2_5", "pm10", "no2", "o3", "temperature", "humidity"]
CIBLE = "is_anomaly"
EXPERIENCE = "kan26-pipeline-postgresql"
SEUIL_PM25 = 50.0  # regle PM2.5 de KAN-13, utilisee comme reference
MINIMUM = 1000
REQUETE = f"""
    SELECT event_id, sensor_id, timestamp, {", ".join(FEATURES)}, {CIBLE}
    FROM public.air_quality_measurements
    ORDER BY timestamp, source_partition, source_offset
"""


def lire_postgres():
    """Lit les mesures avec les memes variables d'environnement que dataops/streaming/storage.py."""
    import psycopg
    from dotenv import dotenv_values

    # Lire le fichier sans l'exporter : son MLFLOW_TRACKING_URI ne vaut que dans le reseau Docker
    env = {**dotenv_values(t.DOSSIER.parent / ".env", encoding="utf-8-sig"), **os.environ}
    with psycopg.connect(host=env.get("POSTGRES_HOST", "localhost"),
                         port=int(env.get("POSTGRES_PORT", "5432")),
                         dbname=env.get("POSTGRES_DB", "air_quality"),
                         user=env.get("POSTGRES_USER", "air_quality_user"),
                         password=env.get("POSTGRES_PASSWORD"), connect_timeout=10) as conn:
        curseur = conn.execute(REQUETE)
        return pd.DataFrame(curseur.fetchall(), columns=[c.name for c in curseur.description])


def decouper(mesures):
    """Decoupage chronologique 70/15/15, sans partager un meme instant entre deux jeux."""
    if len(mesures) < MINIMUM:
        raise ValueError(f"Seulement {len(mesures)} mesures dans PostgreSQL, il en faut au moins {MINIMUM}. "
                         "Lance d'abord le producteur Kafka puis les vues Spark publish et storage.")
    d = mesures.sort_values("timestamp", kind="stable").reset_index(drop=True)
    c1, c2 = d["timestamp"].iloc[int(len(d) * 0.70)], d["timestamp"].iloc[int(len(d) * 0.85)]
    jeux = {"train": d[d["timestamp"] < c1],
            "val": d[(d["timestamp"] >= c1) & (d["timestamp"] < c2)],
            "test": d[d["timestamp"] >= c2]}
    for nom, jeu in jeux.items():
        if jeu[CIBLE].nunique() < 2:
            raise ValueError(f"Le jeu {nom} doit contenir des mesures normales et des anomalies")
    return jeux


def autocorrelation(mesures):
    """Lien moyen entre une mesure de PM2.5 et la suivante du meme capteur (0 = aucun, 1 = parfait)."""
    return float(mesures.groupby("sensor_id")["pm2_5"].apply(lambda s: s.autocorr(1)).mean())


def entrainer_pipeline(mesures=None, dossier=t.DOSSIER / "data" / "pipeline",
                       fichier_config=t.DOSSIER / "config_kan26.json", tracking_uri=None):
    """Point d'entree, utilisable depuis Airflow. Meme format de retour que train.entrainer."""
    config = json.loads(Path(fichier_config).read_text(encoding="utf-8"))
    graine = config["graine"]
    mesures = lire_postgres() if mesures is None else mesures
    jeux = decouper(mesures)
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    for nom, jeu in jeux.items():
        jeu.to_csv(dossier / f"{nom}.csv", index=False)
        print(f"{nom:5} : {len(jeu)} mesures, {int(jeu[CIBLE].sum())} anomalies")

    mlflow.set_tracking_uri(tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(EXPERIENCE)
    train, val = jeux["train"], jeux["val"]  # le test est seulement enregistre, pour KAN-27
    yt, yv = train[CIBLE].astype(int), val[CIBLE].astype(int)
    donnees = (train[FEATURES].astype(float), yt, val[FEATURES].astype(float), yv)
    lien = autocorrelation(train)
    print(f"Lien entre une mesure et la suivante : {lien:.3f} (proche de 0 : pas de prevision possible)"
          if abs(lien) < 0.1 else f"Lien entre une mesure et la suivante : {lien:.3f}")
    communs = {"tache": "classification", "cible": "is_anomaly (KAN-13)", "source": "PostgreSQL",
               "graine": graine, "lignes_train": len(train), "lignes_val": len(val),
               "sha256_train": t.empreinte(dossier / "train.csv"), "sha256_val": t.empreinte(dossier / "val.csv"),
               "code_version": t.version_code(), "autocorrelation_pm2_5": round(lien, 4),
               "taux_anomalie_train": round(yt.mean(), 4), "taux_anomalie_val": round(yv.mean(), 4)}
    ref = t.reference("classification", np.nextafter(SEUIL_PM25, 0), donnees, communs, nom="regle_pm2_5",
                      colonne="pm2_5", regle=f"anomalie si pm2_5 >= {SEUIL_PM25:g}")
    return t.comparer("classification", config["classification"], donnees, graine, communs, ref)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    entrainer_pipeline()
