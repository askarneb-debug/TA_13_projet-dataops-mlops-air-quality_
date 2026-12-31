"""KAN-29 : rejoue de vraies mesures OpenAQ dans Kafka et prevoit chaque heure suivante avec l'API.

    rejouer : openaq_maroc.csv -> Kafka (topic openaq_measurements)
    suivre  : Kafka -> PostgreSQL -> API de prediction -> PostgreSQL
    bilan   : compare les previsions aux vraies valeurs, arrivees une heure plus tard

Par defaut, les mesures viennent du jeu de test de KAN-25 : le modele ne les a pas vues pendant
son entrainement.

Usage : python mlops/flux/flux_openaq.py suivre --vider      (terminal 1, a lancer en premier)
        python mlops/flux/flux_openaq.py rejouer             (terminal 2)
        python mlops/flux/flux_openaq.py bilan
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import psycopg
from confluent_kafka import OFFSET_END, Consumer, KafkaError, KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic
from dotenv import dotenv_values

RACINE = Path(__file__).resolve().parents[2]
TOPIC = "openaq_measurements"
COLONNES = ["pm1", "pm25", "relativehumidity", "temperature"]
DEBUT = "2026-09-24"  # dans le jeu de test, et les trois stations mesurent

AJOUTER_MESURE = f"""
    INSERT INTO public.openaq_measurements (location_id, station, datetime, {", ".join(COLONNES)})
    VALUES (%(location_id)s, %(station)s, %(datetime)s, {", ".join(f"%({c})s" for c in COLONNES)})
    ON CONFLICT (location_id, datetime) DO UPDATE SET
        station = EXCLUDED.station, {", ".join(f"{c} = EXCLUDED.{c}" for c in COLONNES)}
"""
# Une prevision deja faite n'est jamais remplacee : elle doit rester celle d'avant la vraie valeur
AJOUTER_PREVISION = """
    INSERT INTO public.openaq_predictions
        (location_id, heure_prevue, pm25_actuel, pm25_prevu, model_name, model_version)
    VALUES (%(location_id)s, %(heure_prevue)s, %(pm25_actuel)s, %(pm25_prevu)s, %(model_name)s, %(model_version)s)
    ON CONFLICT DO NOTHING
"""
COMPARER = """
    SELECT m.station, m.datetime, m.pm25 AS reel, p.pm25_prevu AS prevu, p.pm25_actuel AS precedent, p.model_version
    FROM public.openaq_predictions p
    JOIN public.openaq_measurements m ON m.location_id = p.location_id AND m.datetime = p.heure_prevue
    WHERE m.pm25 IS NOT NULL
    ORDER BY m.station, m.datetime
"""


# ---------------------------------------------------------------- connexions
def reglages():
    """Fichier .env a la racine, puis variables d'environnement (prioritaires)."""
    return {**dotenv_values(RACINE / ".env", encoding="utf-8-sig"), **os.environ}


def kafka(**options):
    # IPv4 : meme reglage que dataops/iot/topics.py pour Docker Desktop
    return {"bootstrap.servers": reglages().get("KAFKA_BOOTSTRAP_SERVERS") or "localhost:9092",
            "broker.address.family": "v4", **options}


def base():
    env = reglages()
    return psycopg.connect(host=env.get("POSTGRES_HOST") or "localhost", port=int(env.get("POSTGRES_PORT") or 5432),
                           dbname=env.get("POSTGRES_DB") or "air_quality",
                           user=env.get("POSTGRES_USER") or "air_quality_user",
                           password=env.get("POSTGRES_PASSWORD"), connect_timeout=10)


def creer_topic():
    """Le projet interdit la creation automatique des topics (KAN-5)."""
    admin = AdminClient(kafka())
    if TOPIC not in admin.list_topics(timeout=10).topics:
        try:
            admin.create_topics([NewTopic(TOPIC, num_partitions=1, replication_factor=1)])[TOPIC].result(timeout=15)
        except KafkaException as erreur:
            if erreur.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


# ---------------------------------------------------------------- rejouer
def lire_mesures(fichier, debut, heures):
    d = pd.read_csv(fichier, parse_dates=["datetime"])
    debut = pd.Timestamp(debut, tz="UTC")
    d = d[(d["datetime"] >= debut) & (d["datetime"] < debut + pd.Timedelta(hours=heures))]
    if d.empty:
        raise ValueError(f"Aucune mesure dans {fichier} pendant les {heures} heures apres {debut:%Y-%m-%d}")
    return d.sort_values(["datetime", "location_id"])


def message(ligne):
    """Une mesure, au format de l'API. Une valeur absente devient null."""
    return {"location_id": int(ligne.location_id), "station": ligne.location,
            "datetime": ligne.datetime.strftime("%Y-%m-%dT%H:%M:%SZ"),
            **{c: None if pd.isna(getattr(ligne, c)) else float(getattr(ligne, c)) for c in COLONNES}}


def rejouer(fichier, debut, heures, pause):
    mesures = lire_mesures(fichier, debut, heures)
    creer_topic()
    producteur = Producer(kafka(**{"enable.idempotence": True, "acks": "all"}))
    echecs, envoyes = [], 0
    try:
        for heure, groupe in mesures.groupby("datetime"):
            for ligne in groupe.itertuples():
                m = message(ligne)
                producteur.produce(TOPIC, key=str(m["location_id"]), value=json.dumps(m, allow_nan=False),
                                   on_delivery=lambda erreur, _: echecs.append(erreur) if erreur else None)
            if producteur.flush(15) or echecs:
                raise KafkaException(echecs[0] if echecs else KafkaError(KafkaError._MSG_TIMED_OUT))
            envoyes += len(groupe)
            if heure.hour == 0:
                print(f"{heure:%d/%m/%Y} : {envoyes} mesures envoyees", flush=True)
            time.sleep(pause)
    except KeyboardInterrupt:
        print("Arret demande")
    print(f"Termine : {envoyes} mesures envoyees dans Kafka ({TOPIC})")


# ---------------------------------------------------------------- suivre
def demander_prevision(api, location_id):
    """Prevision de l'API pour la derniere heure enregistree, ou la raison de son absence."""
    try:
        with urllib.request.urlopen(f"{api}/stations/{location_id}/pm25", timeout=15) as reponse:
            return json.load(reponse), None
    except urllib.error.HTTPError as erreur:
        try:
            return None, json.load(erreur)["detail"]
        except (ValueError, KeyError, TypeError):
            return None, f"HTTP {erreur.code}"
    except OSError:
        return None, f"API injoignable sur {api}"


def sans_nombres(texte):
    return re.sub(r"\d+", "", texte or "")


def traiter(conn, contenu, api):
    """Enregistre une mesure, puis la prevision de l'heure suivante. Renvoie (mesure, prevision, raison)."""
    m = json.loads(contenu)
    with conn.transaction():
        conn.execute(AJOUTER_MESURE, m)
    prevision, raison = demander_prevision(api, m["location_id"])
    if prevision:
        with conn.transaction():
            conn.execute(AJOUTER_PREVISION, {**prevision, "location_id": m["location_id"]})
    return m, prevision, raison


def suivre(api, vider, arret=None):
    """Lit Kafka jusqu'a Ctrl+C. La position n'est validee qu'apres l'ecriture dans PostgreSQL."""
    creer_topic()
    consommateur = Consumer(kafka(**{"group.id": "kan29-openaq", "enable.auto.commit": False,
                                     "auto.offset.reset": "earliest"}))

    def pret(c, partitions):
        if vider:  # nouvelle demonstration : ignorer les anciens messages
            for p in partitions:
                p.offset = OFFSET_END
        c.assign(partitions)
        print("Pret : lancer maintenant rejouer dans un autre terminal (Ctrl+C pour arreter)", flush=True)

    recus = prevus = 0
    derniere_raison = None
    with base() as conn:
        conn.autocommit = True
        conn.execute((Path(__file__).parent / "tables.sql").read_text(encoding="utf-8"))
        if vider:
            conn.execute("TRUNCATE public.openaq_measurements, public.openaq_predictions")
        consommateur.subscribe([TOPIC], on_assign=pret)
        try:
            while arret is None or not arret(recus):
                msg = consommateur.poll(0.5)
                if msg is None:
                    continue
                if msg.error():
                    raise KafkaException(msg.error())
                m, prevision, raison = traiter(conn, msg.value(), api)
                consommateur.commit(msg, asynchronous=False)
                recus += 1
                if prevision:
                    prevus += 1
                    print(f"{m['datetime'][:13]}h  {m['station'][:22]:22}  PM2.5 {prevision['pm25_actuel']:6.1f}"
                          f"  ->  prevue dans une heure {prevision['pm25_prevu']:6.1f}", flush=True)
                elif sans_nombres(raison) != sans_nombres(derniere_raison):  # ne pas repeter chaque heure
                    print(f"{m['datetime'][:13]}h  {m['station'][:22]:22}  pas de prevision : {raison}", flush=True)
                derniere_raison = raison
        except KeyboardInterrupt:
            print("Arret demande")
        finally:
            consommateur.close()
    print(f"{recus} mesures enregistrees, {prevus} previsions")


# ---------------------------------------------------------------- bilan
def erreurs(d):
    return pd.Series({"previsions": len(d), "erreur_modele": (d["prevu"] - d["reel"]).abs().mean(),
                      "erreur_reference": (d["precedent"] - d["reel"]).abs().mean()})


def bilan(graphique):
    with base() as conn:
        curseur = conn.execute(COMPARER)
        d = pd.DataFrame(curseur.fetchall(), columns=[c.name for c in curseur.description])
    if d.empty:
        raise ValueError("Aucune prevision a comparer : lancer suivre, puis rejouer au moins 26 heures")
    tableau = pd.DataFrame({nom: erreurs(g) for nom, g in [*d.groupby("station"), ("TOTAL", d)]}).T
    tableau["previsions"] = tableau["previsions"].astype(int)
    print(tableau.round(2).to_string())
    print("\nErreur moyenne en ug/m3. Reference : « dans une heure, ce sera comme maintenant ».")
    tracer(d, Path(graphique))
    print(f"Graphique : {graphique}")
    return tableau


def tracer(d, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stations = list(d.groupby("station"))
    fig, axes = plt.subplots(len(stations), 1, figsize=(10, 2.8 * len(stations)), sharex=True, squeeze=False)
    for ax, (nom, g) in zip(axes[:, 0], stations):
        # Une ligne vide par heure manquante, pour ne pas relier deux mesures eloignees
        g = g.set_index(pd.to_datetime(g["datetime"], utc=True))[["reel", "prevu"]].asfreq("h")
        ax.plot(g.index, g["reel"], color="#257de0", lw=2, label="Mesure réelle")
        ax.plot(g.index, g["prevu"], color="#f47230", lw=2, label="Prévision faite une heure avant")
        ax.set_title(nom, loc="left", fontsize=11)
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    fig.autofmt_xdate(rotation=0, ha="center")
    fig.tight_layout()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- commandes
def principal(arguments=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commandes = a.add_subparsers(dest="commande", required=True)
    r = commandes.add_parser("rejouer", help="envoyer les mesures OpenAQ dans Kafka")
    r.add_argument("--fichier", default=RACINE / "ml" / "data" / "openaq_maroc.csv")
    r.add_argument("--debut", default=DEBUT, help=f"premier jour, AAAA-MM-JJ (defaut {DEBUT})")
    r.add_argument("--heures", type=int, default=168, help="nombre d'heures a rejouer (defaut 168, une semaine)")
    r.add_argument("--pause", type=float, default=1.0, help="secondes pour une heure reelle (defaut 1)")
    s = commandes.add_parser("suivre", help="enregistrer les mesures et demander les previsions")
    # 127.0.0.1 et non localhost : Windows essaie d'abord IPv6 et perd environ 2 secondes par appel
    s.add_argument("--api", default="http://127.0.0.1:8000")
    s.add_argument("--vider", action="store_true", help="effacer le flux precedent (tables openaq_* seulement)")
    b = commandes.add_parser("bilan", help="comparer les previsions aux vraies valeurs")
    b.add_argument("--graphique", default=RACINE / "preuves" / "flux_openaq.png")
    args = a.parse_args(arguments)
    if args.commande == "rejouer":
        if args.heures < 1 or args.pause < 0:
            a.error("--heures doit etre positif et --pause ne peut pas etre negatif")
        rejouer(args.fichier, args.debut, args.heures, args.pause)
    elif args.commande == "suivre":
        suivre(args.api.rstrip("/"), args.vider)
    else:
        bilan(args.graphique)


if __name__ == "__main__":
    try:
        principal()
    except (KafkaException, psycopg.Error, ValueError, OSError) as erreur:
        sys.exit(f"Arret : {erreur}")
