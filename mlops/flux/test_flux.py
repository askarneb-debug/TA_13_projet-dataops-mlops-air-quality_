"""Tests de flux_openaq.py (KAN-29), sans Kafka ni PostgreSQL."""
import json

import pandas as pd
import pytest

import flux_openaq as f


@pytest.fixture
def fichier(tmp_path):
    d = pd.DataFrame({"location_id": [2, 1] * 30, "location": ["B", "A"] * 30,
                      "datetime": pd.date_range("2026-09-24", periods=30, freq="h", tz="UTC").repeat(2),
                      "pm1": 1.0, "pm25": 2.0, "relativehumidity": 50.0, "temperature": 20.0})
    d.loc[0, "pm25"] = None
    d.to_csv(tmp_path / "x.csv", index=False)
    return tmp_path / "x.csv"


def test_mesures_dans_l_ordre_et_limitees(fichier):
    d = f.lire_mesures(fichier, "2026-09-24", 5)
    assert len(d) == 10 and d["datetime"].is_monotonic_increasing
    assert list(d["location_id"][:2]) == [1, 2]
    with pytest.raises(ValueError, match="Aucune mesure"):
        f.lire_mesures(fichier, "2030-01-01", 5)


def test_message_json_valide(fichier):
    messages = [f.message(x) for x in f.lire_mesures(fichier, "2026-09-24", 1).itertuples()]
    assert messages[0] == {"location_id": 1, "station": "A", "datetime": "2026-09-24T00:00:00Z",
                           "pm1": 1.0, "pm25": 2.0, "relativehumidity": 50.0, "temperature": 20.0}
    assert messages[1]["pm25"] is None  # jamais NaN, interdit en JSON
    json.dumps(messages, allow_nan=False)


def test_api_arretee():
    prevision, raison = f.demander_prevision("http://127.0.0.1:9", 1)
    assert prevision is None and "injoignable" in raison


def test_erreurs_du_bilan():
    d = pd.DataFrame({"reel": [10.0, 20.0], "prevu": [11.0, 17.0], "precedent": [10.0, 10.0]})
    assert f.erreurs(d).to_dict() == {"previsions": 2, "erreur_modele": 2.0, "erreur_reference": 5.0}


def test_graphique(tmp_path):
    heures = pd.date_range("2026-09-24", periods=3, freq="h", tz="UTC")
    f.tracer(pd.DataFrame({"station": "A", "datetime": heures, "reel": [1, 2, 3], "prevu": [2, 2, 2]}), tmp_path / "g.png")
    assert (tmp_path / "g.png").stat().st_size > 0
