"""Tests de l'API (KAN-29). Donnees fictives et MLflow local : ni Docker ni telechargement."""
import copy
import json
import runpy
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ML = Path(__file__).resolve().parents[2] / "ml"
sys.path.append(str(ML))

import gestion
import mesures
import registry as r
import train as t
from main import creer_app
from preparation import MESURES, MesuresInsuffisantes, preparer
from schemas import EXEMPLE
from test_registry import NOM, deux_versions, modeles, registre, soumettre  # noqa: F401 (fixtures de KAN-28)


@pytest.fixture
def requete():
    return copy.deepcopy(EXEMPLE)


@pytest.fixture
def api(registre, modeles):
    """API sans modele au depart. La surveillance automatique est testee a part."""
    g = gestion.Gestionnaire(modeles[1])
    g.surveiller = lambda intervalle: None
    with TestClient(creer_app(g), raise_server_exceptions=False) as client:
        yield client


@pytest.fixture
def api_prete(api, registre, modeles):
    for tache in r.MODELES:
        assert soumettre(registre, modeles, tache, "random_forest")["decision"] == "promotion"
    assert api.post("/model/reload").json()["change"] == {"classification": True, "regression": True}
    return api


# ---------------------------------------------------------------- preparation identique a KAN-25
def test_memes_variables_que_kan25(tmp_path, monkeypatch):
    """Execute le vrai script prepare_data.py et compare avec le calcul de l'API, trous compris."""
    rng, n = np.random.default_rng(0), 400
    brut = pd.DataFrame({"location_id": 1, "datetime": pd.date_range("2026-01-30", periods=n, freq="h", tz="UTC"),
                         "pm1": rng.uniform(1, 20, n), "pm10": rng.uniform(5, 50, n), "pm25": rng.uniform(2, 40, n),
                         "relativehumidity": rng.uniform(20, 90, n), "temperature": rng.uniform(5, 35, n)})
    brut.loc[100:102, ["pm25", "pm1"]] = np.nan  # trou de 3 heures, comble
    brut.loc[200:204, "pm25"] = np.nan  # trou de 5 heures, comble en partie
    (tmp_path / "ml/data").mkdir(parents=True)
    brut.to_csv(tmp_path / "ml/data/openaq_maroc.csv", index=False)
    monkeypatch.chdir(tmp_path)
    for nom in ("set_tracking_uri", "set_experiment", "log_params", "log_metrics", "log_artifact"):
        monkeypatch.setattr(mlflow, nom, lambda *a, **k: None)
    monkeypatch.setattr(mlflow, "start_run", lambda **k: __import__("contextlib").nullcontext())
    runpy.run_path(str(ML / "prepare_data.py"))
    attendu = pd.concat([pd.read_csv(tmp_path / f"ml/data/{j}.csv", parse_dates=["datetime"])
                         for j in ("train", "val", "test")]).set_index("datetime")

    compares = 0
    for fin in range(48, n - 1):
        fenetre = brut.iloc[fin - 48:fin + 1]
        try:
            ligne, heure = preparer(fenetre[["datetime", *MESURES]].to_dict("records"), t.FEATURES)
        except MesuresInsuffisantes:
            continue  # l'API refuse les cas incomplets, elle n'invente rien
        np.testing.assert_allclose(ligne.iloc[0], attendu.loc[heure, t.FEATURES].astype(float), rtol=1e-9)
        compares += 1
    assert compares > 300


def test_heure_convertie_en_utc(requete):
    en_utc, _ = preparer(requete["mesures"], t.FEATURES)
    for m in requete["mesures"]:
        m["datetime"] = pd.Timestamp(m["datetime"]).tz_convert("Africa/Casablanca").isoformat()
    pd.testing.assert_frame_equal(en_utc, preparer(requete["mesures"], t.FEATURES)[0])


# ---------------------------------------------------------------- predictions
def test_prediction_pm25(api_prete, registre, requete):
    rep = api_prete.post("/predict/pm25", json=requete)
    corps = rep.json()
    assert rep.status_code == 200 and (corps["model_name"], corps["model_version"]) == (NOM, 1)
    ligne, _ = preparer(requete["mesures"], t.FEATURES)
    attendu = mlflow.sklearn.load_model(f"models:/{NOM}@champion").predict(ligne)[0]
    assert corps["pm25_prevu"] == pytest.approx(attendu, abs=0.01)
    assert corps["temps_inference_ms"] > 0 and corps["station"] == "Marrakech"
    assert pd.Timestamp(corps["heure_prevue"]) - pd.Timestamp(corps["derniere_mesure"]) == pd.Timedelta(hours=1)


@pytest.mark.parametrize("seuil, classe", [(0.0, "Anomalie"), (1.1, "Normal")])
def test_prediction_anomalie_ou_normal(api_prete, requete, seuil, classe):
    api_prete.app.state.gestionnaire.etat("classification")["infos"]["threshold"] = seuil
    corps = api_prete.post("/predict", json=requete).json()
    assert corps["prediction"] == classe and 0 <= corps["probabilite_anomalie"] <= 1
    assert corps["model_name"] == r.MODELES["classification"][0] and corps["model_version"] == 1


def test_ordre_des_mesures_sans_importance(api_prete, requete):
    un = api_prete.post("/predict/pm25", json=requete).json()["pm25_prevu"]
    requete["mesures"].reverse()
    assert api_prete.post("/predict/pm25", json=requete).json()["pm25_prevu"] == un


def test_petit_trou_accepte(api_prete, requete):
    for m in requete["mesures"][10:13]:
        m["pm25"] = None
    assert api_prete.post("/predict/pm25", json=requete).status_code == 200


# ---------------------------------------------------------------- donnees refusees
def modifier(indice, **valeurs):
    return lambda q: q["mesures"][indice].update(valeurs)


@pytest.mark.parametrize("changer, erreur, indice", [
    (modifier(-1, pm25=-5), "donnees_invalides", "mesures.24.pm25"),
    (modifier(3, relativehumidity=140), "donnees_invalides", "mesures.3.relativehumidity"),
    (modifier(3, pm1="beaucoup"), "donnees_invalides", "mesures.3.pm1"),
    (modifier(3, pm2_5=12), "donnees_invalides", "mesures.3.pm2_5"),
    (modifier(3, datetime="2026-12-16T01:00:00"), "donnees_invalides", "mesures.3.datetime"),
    (modifier(3, datetime="2026-12-16T01:20:00Z"), "donnees_invalides", "mesures.3.datetime"),
    (lambda q: q["mesures"][3].pop("temperature"), "donnees_invalides", "mesures.3.temperature"),
    (lambda q: q["mesures"].pop(), "donnees_invalides", "mesures"),
    (lambda q: q.clear(), "donnees_invalides", "mesures"),
    (lambda q: q["mesures"].append(copy.deepcopy(q["mesures"][-1])), "mesures_insuffisantes", "doublon"),
    (modifier(3, datetime="2026-01-01T00:00:00Z"), "mesures_insuffisantes", "heure par heure"),
    (modifier(-1, temperature=None), "mesures_insuffisantes", "temperature"),
    (modifier(0, pm25=None), "mesures_insuffisantes", "pm25_lag24"),
])
def test_donnees_refusees(api_prete, requete, changer, erreur, indice):
    changer(requete)
    rep = api_prete.post("/predict/pm25", json=requete)
    assert rep.status_code == 422 and rep.json()["erreur"] == erreur and indice in rep.text


@pytest.mark.parametrize("corps", ["{pas du json", json.dumps(EXEMPLE).replace("34.8", "NaN")])
def test_json_incorrect(api_prete, corps):
    rep = api_prete.post("/predict/pm25", content=corps, headers={"Content-Type": "application/json"})
    assert rep.status_code == 422 and rep.json()["erreur"] == "donnees_invalides"


# ---------------------------------------------------------------- modele absent ou refuse
def test_aucun_champion(api, requete):
    api.post("/model/reload")
    assert api.get("/health").status_code == 200
    assert api.get("/ready").status_code == 503
    rep = api.post("/predict", json=requete)
    assert rep.status_code == 503 and rep.json()["erreur"] == "aucun_champion"


def test_modele_refuse_jamais_utilise(api, registre, modeles, requete):
    """Situation reelle du projet : regression en service, detection d'anomalie refusee par KAN-27."""
    soumettre(registre, modeles, "regression", "random_forest")
    soumettre(registre, modeles, "classification", "random_forest", accepte=False)
    api.post("/model/reload")
    assert api.post("/predict", json=requete).status_code == 503
    assert api.post("/predict/pm25", json=requete).status_code == 200
    assert api.get("/ready").json() == {"pret": True, "modeles": {"classification": False, "regression": True}}
    assert api.get("/ready", params={"tache": "classification"}).status_code == 503
    # Meme si quelqu'un pose l'alias a la main dans l'interface de MLflow
    registre.set_registered_model_alias(r.MODELES["classification"][0], "champion", "1")
    api.post("/model/reload")
    rep = api.post("/predict", json=requete)
    assert rep.status_code == 503 and rep.json()["erreur"] == "modele_refuse"


def test_mlflow_arrete_au_demarrage(requete):
    g = gestion.Gestionnaire("http://127.0.0.1:9")
    g.surveiller = lambda intervalle: None
    with TestClient(creer_app(g)) as client:
        assert client.get("/health").status_code == 200
        client.post("/model/reload")
        rep = client.post("/predict/pm25", json=requete)
        assert rep.status_code == 503 and rep.json()["erreur"] == "mlflow_indisponible"


def test_mlflow_arrete_apres_chargement(api_prete, modeles, requete):
    """Le champion deja charge continue de servir, et le probleme reste visible dans /model."""
    g = api_prete.app.state.gestionnaire
    g.tracking_uri = "http://127.0.0.1:9"
    api_prete.post("/model/reload")
    assert api_prete.post("/predict/pm25", json=requete).status_code == 200
    assert api_prete.get("/model").json()["regression"]["erreur"] == "mlflow_indisponible"
    g.tracking_uri = modeles[1]
    api_prete.post("/model/reload")
    assert api_prete.get("/model").json()["regression"]["erreur"] is None


def test_variables_incompatibles(api, registre, modeles, monkeypatch):
    soumettre(registre, modeles, "regression", "random_forest")
    monkeypatch.setattr(gestion, "FEATURES", [*t.FEATURES[:-1], "autre"])
    api.post("/model/reload")
    etat = api.get("/model").json()["regression"]
    assert not etat["disponible"] and etat["erreur"] == "modele_refuse" and "autre" in etat["detail"]


def test_erreur_interne_sans_details(api_prete, requete, monkeypatch):
    monkeypatch.setattr("main.predire", lambda *a: 1 / 0)
    rep = api_prete.post("/predict/pm25", json=requete)
    assert rep.status_code == 500 and rep.json()["erreur"] == "erreur_interne" and "division" not in rep.text


# ---------------------------------------------------------------- promotion, rollback, rechargement
def test_promotion_puis_rollback(api, deux_versions, modeles, requete):
    def version():
        return api.post("/predict/pm25", json=requete).json()["model_version"]

    api.post("/model/reload")
    assert version() == 2
    r.rollback(deux_versions, "regression", "essai")
    assert version() == 2  # pas encore recharge
    assert api.post("/model/reload").json()["change"]["regression"] is True
    assert version() == 1
    r.rollback(deux_versions, "regression", "retour", version=2)
    api.post("/model/reload")
    assert version() == 2


def test_modele_charge_une_seule_fois(api_prete, requete, monkeypatch):
    monkeypatch.setattr(r, "charger", lambda *a, **k: pytest.fail("rechargement inutile"))
    assert api_prete.post("/model/reload").json()["change"] == {"classification": False, "regression": False}
    for _ in range(3):
        assert api_prete.post("/predict/pm25", json=requete).status_code == 200


def test_surveillance_automatique(registre, modeles, monkeypatch):
    """Sans aucun appel a /model/reload, une promotion est prise en compte."""
    monkeypatch.setenv("API_VERIFICATION_S", "0.2")
    soumettre(registre, modeles, "regression", "random_forest")
    with TestClient(creer_app(gestion.Gestionnaire(modeles[1]))) as client:
        for _ in range(100):
            if client.get("/ready").status_code == 200:
                break
            gestion.threading.Event().wait(0.2)
        assert client.get("/model").json()["regression"]["model_version"] == 1


# ---------------------------------------------------------------- flux OpenAQ (Kafka -> PostgreSQL)
@pytest.fixture
def lignes(requete, monkeypatch):
    """Lignes que PostgreSQL renverrait pour la station 7, de la plus recente a la plus ancienne."""
    contenu = [("Marrakech", pd.Timestamp(m["datetime"]).to_pydatetime(), *(m[c] for c in MESURES))
               for m in reversed(requete["mesures"])]
    monkeypatch.setattr(mesures, "interroger", lambda sql, p=(): contenu if p == (7,) else [])
    return contenu


def test_prevision_depuis_le_flux(api_prete, lignes, requete):
    corps = api_prete.get("/stations/7/pm25").json()
    assert corps["station"] == "Marrakech" and corps["pm25_actuel"] == requete["mesures"][-1]["pm25"]
    assert corps["pm25_prevu"] == api_prete.post("/predict/pm25", json=requete).json()["pm25_prevu"]


def test_flux_avec_heures_absentes(api_prete, lignes):
    del lignes[10:12]
    assert api_prete.get("/stations/7/pm25").status_code == 200
    del lignes[10:14]
    lignes[15:] = []
    rep = api_prete.get("/stations/7/pm25")
    assert rep.status_code == 422 and rep.json()["erreur"] == "mesures_insuffisantes"


def test_station_inconnue(api_prete, lignes):
    rep = api_prete.get("/stations/8/pm25")
    assert rep.status_code == 404 and rep.json()["erreur"] == "station_inconnue"


def test_postgresql_arrete(api_prete, requete, monkeypatch):
    monkeypatch.setenv("POSTGRES_HOST", "127.0.0.1")
    monkeypatch.setenv("POSTGRES_PORT", "9")
    for adresse in ("/stations", "/stations/7/pm25"):
        rep = api_prete.get(adresse)
        assert rep.status_code == 503 and rep.json()["erreur"] == "flux_indisponible"
    assert api_prete.post("/predict/pm25", json=requete).status_code == 200  # ne depend pas de PostgreSQL


# ---------------------------------------------------------------- documentation
def test_documentation_swagger(api):
    assert api.get("/docs").status_code == 200
    assert {"/health", "/ready", "/model", "/model/reload", "/predict", "/predict/pm25", "/stations",
            "/stations/{location_id}/pm25"} <= set(
        api.get("/openapi.json").json()["paths"])
