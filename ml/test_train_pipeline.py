"""Tests de ml/train_pipeline.py (KAN-26). Mesures fictives et MLflow local : ni Docker ni PostgreSQL."""
import json

import mlflow
import numpy as np
import pandas as pd
import pytest

import train as t
import train_pipeline as p

CONFIG = {"graine": 42, "seuil_anomalie_pm25": 35.4,
          "classification": {"regression_logistique": {"C": [1.0], "class_weight": ["balanced"]},
                             "random_forest": {"n_estimators": [20], "max_depth": [5]}}}


def mesures(n=1500):
    """Imite le simulateur KAN-7 : tirages independants et 10 % de pics."""
    rng = np.random.default_rng(0)
    pic = rng.random(n) < 0.1
    d = pd.DataFrame({
        "event_id": [f"raw_data:0:{i}" for i in range(n)], "sensor_id": [f"CAP_{i % 3 + 1:03d}" for i in range(n)],
        # Deux mesures par instant, pour verifier que le decoupage ne les separe pas
        "timestamp": pd.Timestamp("2026-12-28", tz="UTC") + pd.to_timedelta(np.arange(n) // 2, unit="s"),
        "pm2_5": np.where(pic, rng.uniform(80, 160, n), rng.uniform(4, 20, n)),
        "no2": np.where(pic, rng.uniform(90, 180, n), rng.uniform(10, 45, n)),
        "o3": rng.uniform(20, 95, n), "temperature": rng.uniform(15, 32, n), "humidity": rng.uniform(35, 90, n)})
    d["pm10"] = d["pm2_5"] + rng.uniform(4, 24, n)
    d["is_anomaly"] = pic
    return d


@pytest.fixture(scope="module")
def resultat(tmp_path_factory):
    base = tmp_path_factory.mktemp("pipeline")
    (base / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    uri = f"sqlite:///{(base / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(p.EXPERIENCE, artifact_location=(base / "artefacts").as_uri())
    return p.entrainer_pipeline(mesures(), base / "data", base / "config.json", uri), base


def test_decoupage_chronologique():
    jeux = p.decouper(mesures().sample(frac=1, random_state=0))
    assert jeux["train"]["timestamp"].max() < jeux["val"]["timestamp"].min()
    assert jeux["val"]["timestamp"].max() < jeux["test"]["timestamp"].min()
    assert sum(map(len, jeux.values())) == 1500


def test_base_presque_vide_refusee():
    with pytest.raises(ValueError, match="au moins"):
        p.decouper(mesures(50))


def test_etiquette_absente_des_variables():
    assert not {"is_anomaly", "anomaly_reasons"} & set(p.FEATURES)


def test_mesures_simulees_sans_lien_temporel():
    assert abs(p.autocorrelation(mesures())) < 0.1


def test_regles_retrouvees_et_tracees(resultat):
    r, _ = resultat
    json.dumps(r)
    assert [c["modele"] for c in r["candidats"]] == ["regle_pm2_5", "regression_logistique", "random_forest"]
    assert r["f1_score"] > 0.95
    run = mlflow.MlflowClient().get_run(r["run_id"])
    assert run.data.params["source"] == "PostgreSQL" and run.data.params["cible"] == "is_anomaly (KAN-13)"


def test_modele_rechargeable(resultat):
    r, base = resultat
    val = pd.read_csv(base / "data" / "val.csv")
    pipe = mlflow.sklearn.load_model(f"runs:/{r['run_id']}/model")
    proba = pipe.predict_proba(val[p.FEATURES].astype(float))[:, 1]
    m = t.mesurer("classification", val["is_anomaly"].astype(int), proba, r["threshold"])
    assert m["f1_score"] == pytest.approx(r["f1_score"])
