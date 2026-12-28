"""Tests de KAN-30, sans Docker : resultats du script de validation et operateur MLflow d'Airflow (KAN-22)."""
import importlib
import json
import sys
import types
from pathlib import Path

import pytest

import valider as v


@pytest.fixture(autouse=True)
def resultats():
    v.RESULTATS.clear()
    yield v.RESULTATS
    v.RESULTATS.clear()


def absent():
    raise v.NonVerifie("service arrêté")


@pytest.mark.parametrize("fonction, attendu", [
    (lambda: (True, "bien"), "OK"), (lambda: (False, "mal"), "ECHEC"),
    (lambda: 1 / 0, "ECHEC"), (absent, "NON VERIFIE")])
def test_resultat_d_un_controle(resultats, fonction, attendu):
    v.controler("partie", "controle", fonction)
    assert resultats[0]["resultat"] == attendu


def test_rapport_ne_cache_pas_les_echecs():
    v.noter("1. A", "premier", "OK", "a | b")
    v.noter("1. A", "second", "ECHEC", "raison")
    v.noter("2. B", "troisieme", "NON VERIFIE", "absent")
    texte = v.rediger(["donnees"], 1)
    assert "1 contrôles réussis, 1 échec(s), 1 non vérifié(s)" in texte and "Validation partielle" in texte
    assert "| second | ÉCHEC | raison |" in texte and "a / b" in texte


@pytest.mark.parametrize("texte, attendu", [
    ("import cerise", False), ("ADRESSE=http://cerise:5000", False), ("DB_PASSWORD=${MOT}", False),
    ("DB_PASSWORD=cerise", True), ('password: "cerise"', True), ("postgresql://cerise:cerise@db/x", True),
    ("la valeur Xy12-ab est ici", True), ("cle AKIA" + "A" * 16, True)])
def test_recherche_de_secrets(texte, attendu):
    assert v.contient_secret(texte, ["cerise", "Xy12-ab"]) == attendu


def test_registre_d_essai_remis_en_place_apres_une_erreur():
    class Client:
        def search_registered_models(self, _):
            return []
    avant = v.r.MODELES, v.r.DECISIONS, dict(v.t.EXPERIENCES), dict(v.e.TACHES["regression"])
    with pytest.raises(RuntimeError), v.registre_essai(Client()):
        assert v.r.MODELES["regression"][0] == v.NOM_ESSAI
        raise RuntimeError
    assert (v.r.MODELES, v.r.DECISIONS, v.t.EXPERIENCES, v.e.TACHES["regression"]) == avant


def test_operateur_airflow_accepte_par_mlflow(monkeypatch):
    """MLflow refuse (HTTP 400) une metrique sans horodatage. Le run doit aussi etre termine."""
    modeles = types.ModuleType("airflow.models")
    modeles.BaseOperator = type("BaseOperator", (), {"__init__": lambda self, **k: None})
    monkeypatch.setitem(sys.modules, "airflow", types.ModuleType("airflow"))
    monkeypatch.setitem(sys.modules, "airflow.models", modeles)
    monkeypatch.syspath_prepend(str(Path(v.RACINE) / "airflow" / "plugins"))
    operateur = importlib.import_module("mlflow_operator").MLflowRegistryOperator(run_date="2026-12-28")
    envois = {}

    def requete(chemin, method="GET", payload=None):
        envois[chemin.split("/mlflow/")[1].split("?")[0]] = payload
        return {"experiment": {"experiment_id": "1"}, "run": {"info": {"run_id": "abc"}}}
    monkeypatch.setattr(operateur, "_mlflow_request", requete)
    ti = types.SimpleNamespace(xcom_pull=lambda task_ids: {"f1_score": 0.9} if task_ids == "evaluate_model" else {})
    assert operateur.execute({"ti": ti})["status"] == "LOGGED_TO_MLFLOW"
    json.dumps(envois)
    assert all(m["timestamp"] > 0 for m in envois["runs/log-batch"]["metrics"])
    assert envois["runs/update"]["status"] == "FINISHED"
