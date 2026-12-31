"""Tests de ml/train.py (KAN-26). Donnees fictives et MLflow local : ni Docker ni telechargement."""
import json

import mlflow
import numpy as np
import pandas as pd
import pytest

import train as t


def jeu(debut, n, graine):
    """Deux stations horaires avec une PM2.5 qui varie lentement et depasse parfois le seuil."""
    rng = np.random.default_rng(graine)
    stations = []
    for sid in (1, 2):
        pm = 25 + 15 * np.sin(np.arange(n + 1) / 8 + sid) + rng.normal(0, 3, n + 1)
        d = pd.DataFrame({"location_id": sid, "datetime": pd.date_range(debut, periods=n, freq="h", tz="UTC"),
                          "pm25": pm[:-1], "cible_pm25": pm[1:]})
        d["pm1"], d["relativehumidity"], d["temperature"] = d["pm25"] * 0.6, 50.0, 20.0
        d["heure"], d["jour_semaine"], d["mois"] = d["datetime"].dt.hour, d["datetime"].dt.day_of_week, d["datetime"].dt.month
        for k in (1, 3, 24):
            d[f"pm25_lag{k}"] = d["pm25"].shift(k).bfill()
        d["pm25_moy24h"] = d["pm25"].rolling(24, min_periods=1).mean()
        stations.append(d)
    return pd.concat(stations)


CONFIG = {"graine": 42, "seuil_anomalie_pm25": 35.4,
          "classification": {"regression_logistique": {"C": [0.1, 1.0], "class_weight": ["balanced"]},
                             "random_forest": {"n_estimators": [20], "max_depth": [5]}},
          "regression": {"regression_lineaire": {}, "random_forest": {"n_estimators": [20], "max_depth": [5]}}}


@pytest.fixture(autouse=True)
def mlflow_isole():
    """Un test qui change d'adresse MLflow ne doit pas perturber les suivants."""
    uri = mlflow.get_tracking_uri()
    yield
    mlflow.set_tracking_uri(uri)


@pytest.fixture(scope="module")
def dossier(tmp_path_factory):
    """Contient train et val, mais volontairement pas test.csv."""
    d = tmp_path_factory.mktemp("kan26")
    jeu("2026-01-01", 400, 0).to_csv(d / "train.csv", index=False)
    jeu("2026-03-01", 150, 1).to_csv(d / "val.csv", index=False)
    (d / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    return d


def lancer(tache, dossier, base):
    uri = f"sqlite:///{(base / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    nom = t.EXPERIENCES[tache]
    if mlflow.get_experiment_by_name(nom) is None:
        mlflow.create_experiment(nom, artifact_location=(base / "artefacts").as_uri())
    return t.entrainer(tache, dossier, dossier / "config.json", uri)


@pytest.fixture(scope="module")
def classification(dossier, tmp_path_factory):
    return lancer("classification", dossier, tmp_path_factory.mktemp("c"))


def test_cible_a_une_heure_exactement(tmp_path):
    d = jeu("2026-01-01", 50, 0)
    d = d[~((d["location_id"] == 1) & (d["datetime"].dt.hour == 5) & (d["datetime"].dt.day == 1))]
    d.to_csv(tmp_path / "x.csv", index=False)
    # Perdues : la ligne avant le trou, et la derniere de chaque station
    assert len(t.charger(tmp_path / "x.csv")) == len(d) - 3


def test_cible_jamais_dans_les_variables():
    assert not {"cible_pm25", "classe"} & set(t.FEATURES)


def test_normalisation_apprise_sur_le_train_seul(dossier, classification):
    train = t.charger(dossier / "train.csv")
    run = next(c for c in classification["candidats"] if c["modele"] == "regression_logistique")
    pipe = mlflow.sklearn.load_model(f"runs:/{run['run_id']}/model")
    np.testing.assert_allclose(pipe.named_steps["normalisation"].mean_, train[t.FEATURES].mean())


def test_train_apres_validation_refuse(dossier, tmp_path):
    jeu("2026-03-01", 150, 1).to_csv(tmp_path / "train.csv", index=False)
    jeu("2026-01-01", 400, 0).to_csv(tmp_path / "val.csv", index=False)
    with pytest.raises(ValueError, match="avant le debut"):
        t.entrainer("classification", tmp_path, dossier / "config.json", f"sqlite:///{(tmp_path / 'm.db').as_posix()}")


def test_reference_et_deux_modeles(classification):
    assert [c["modele"] for c in classification["candidats"]] == [
        "baseline_persistance", "regression_logistique", "random_forest"]


def test_resultat_compatible_airflow(classification):
    json.dumps(classification)
    assert {"model_type", "threshold", "f1_score", "run_id"} <= classification.keys()


def test_mlflow_parametres_metriques_artefacts(classification):
    client = mlflow.MlflowClient()
    run = client.get_run(classification["run_id"])
    assert {"model_name", "graine", "sha256_train", "code_version", "seuil_decision"} <= run.data.params.keys()
    assert {"accuracy", "precision", "recall", "f1_score", "training_time"} <= run.data.metrics.keys()
    assert {"validation.png", "importance_variables.csv", "essais.csv"} <= {
        a.path for a in client.list_artifacts(classification["run_id"])}


def test_modele_rechargeable(dossier, classification):
    val = t.charger(dossier / "val.csv")
    pipe = mlflow.sklearn.load_model(f"runs:/{classification['run_id']}/model")
    proba = pipe.predict_proba(val[t.FEATURES].astype(float))[:, 1]
    m = t.mesurer("classification", t.cible(val, "classification", 35.4), proba, classification["threshold"])
    assert m["f1_score"] == pytest.approx(classification["f1_score"])


def test_entrainement_reproductible(dossier, classification, tmp_path):
    bis = lancer("classification", dossier, tmp_path)
    for a, b in zip(classification["candidats"], bis["candidats"]):
        assert a["pr_auc"] == pytest.approx(b["pr_auc"]) and a["f1_score"] == pytest.approx(b["f1_score"])


def test_regression(dossier, tmp_path):
    r = lancer("regression", dossier, tmp_path)
    assert len(r["candidats"]) == 3 and all(c["mae"] > 0 for c in r["candidats"])
