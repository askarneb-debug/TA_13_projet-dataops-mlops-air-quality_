"""
DAG du cycle de vie Machine Learning (Projet TA13 - KAN-30)

Lance les scripts de ml/ (KAN-26 a KAN-28) puis previent l'API (KAN-29) :
verifier_services -> entrainer -> evaluer -> registre -> recharger_api ou conserver_champion -> bilan

La promotion est decidee par ml/registry.py, avec les conditions de KAN-27 et KAN-28.
Le planificateur doit utiliser l'image mlops/airflow/Dockerfile (voir mlops/validation/README_KAN30.md).

Parametres :
- tache : regression (PM2.5 dans une heure) ou classification (anomalie dans une heure)
- essai : utilise un registre d'essai. Le modele en service et l'API ne changent pas.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from datetime import datetime, timedelta

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.python import BranchPythonOperator, ExternalPythonOperator, PythonOperator
from airflow.utils.trigger_rule import TriggerRule
from air_quality_alerts import notify_task_failure

logger = logging.getLogger(__name__)
PYTHON_ML = "/opt/ml/venv/bin/python"
MLFLOW = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000").rstrip("/")
API = os.getenv("API_URL", "http://api:8000").rstrip("/")


def _appeler(url: str, methode: str = "GET") -> str:
    requete = urllib.request.Request(url, method=methode)
    with urllib.request.urlopen(requete, timeout=60) as reponse:
        return reponse.read().decode("utf-8")


def verifier_services() -> None:
    """Arrete le DAG tout de suite si MLflow ou l'API ne repond pas."""
    for nom, url in (("MLflow", f"{MLFLOW}/health"), ("API", f"{API}/health")):
        logger.info("%s : %s", nom, _appeler(url))


# Les trois fonctions suivantes s'executent dans l'environnement PYTHON_ML : leurs imports restent a l'interieur
def entrainer(tache):
    import sys
    sys.path.insert(0, "/opt/airflow/ml")
    import train
    r = train.entrainer(tache)
    return {k: r[k] for k in ("model_type", "threshold", "f1_score", "run_id")}


def evaluer(tache):
    import sys
    sys.path.insert(0, "/opt/airflow/ml")
    import evaluate
    r = evaluate.evaluer(tache, dossier_sortie="/tmp/evaluation")
    return {k: r[k] for k in ("accepte", "model_type", "run_id", "run_evaluation")}


def juger(tache, essai):
    import sys
    sys.path.insert(0, "/opt/airflow/ml")
    import registry
    if essai == "True":
        registry.MODELES = {t: (f"essai_airflow_{nom}", f"Essai Airflow (KAN-30), jamais en service. {texte}")
                            for t, (nom, texte) in registry.MODELES.items()}
        registry.DECISIONS = "kan30-essai-airflow-decisions"
    r = registry.traiter(tache)
    registry.afficher(r)
    return {k: r[k] for k in ("model_name", "version", "decision", "promu", "raison", "champion")}


def choisir(ti) -> str:
    return "recharger_api" if ti.xcom_pull(task_ids="registre")["promu"] else "conserver_champion"


def recharger_api() -> dict:
    """L'API relit l'alias champion sans attendre sa verification reguliere."""
    reponse = json.loads(_appeler(f"{API}/model/reload", "POST"))
    logger.info("Modele change dans l'API : %s", reponse["change"])
    return reponse["change"]


def conserver_champion(ti) -> None:
    r = ti.xcom_pull(task_ids="registre")
    logger.info("Pas de promotion, champion en service : %s. Raison : %s", r["champion"] or "aucun", r["raison"])


def bilan(ti) -> dict:
    r = ti.xcom_pull(task_ids="registre")
    logger.info("BILAN : %s version %s, decision %s, champion %s", r["model_name"], r["version"], r["decision"],
                r["champion"] or "aucun")
    return r


with DAG(
    dag_id="ml_lifecycle",
    description="Entrainement, evaluation, registre MLflow et rechargement de l'API (KAN-30)",
    default_args={"owner": "brahim", "retries": 1, "retry_delay": timedelta(seconds=30),
                  "on_failure_callback": notify_task_failure},
    schedule=None,
    start_date=datetime(2026, 12, 15),
    catchup=False,
    max_active_runs=1,
    params={"tache": Param("regression", enum=["regression", "classification"]),
            "essai": Param(False, type="boolean")},
    tags=["ta13", "air-quality", "phase-3", "kan-30"],
) as dag:
    TACHE = "{{ params.tache }}"
    t_services = PythonOperator(task_id="verifier_services", python_callable=verifier_services)
    t_entrainer = ExternalPythonOperator(task_id="entrainer", python=PYTHON_ML, python_callable=entrainer,
                                         op_args=[TACHE], expect_airflow=False)
    t_evaluer = ExternalPythonOperator(task_id="evaluer", python=PYTHON_ML, python_callable=evaluer,
                                       op_args=[TACHE], expect_airflow=False)
    t_registre = ExternalPythonOperator(task_id="registre", python=PYTHON_ML, python_callable=juger,
                                        op_args=[TACHE, "{{ params.essai }}"], expect_airflow=False)
    t_choisir = BranchPythonOperator(task_id="choisir", python_callable=choisir)
    t_recharger = PythonOperator(task_id="recharger_api", python_callable=recharger_api)
    t_conserver = PythonOperator(task_id="conserver_champion", python_callable=conserver_champion)
    t_bilan = PythonOperator(task_id="bilan", python_callable=bilan,
                             trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)

    t_services >> t_entrainer >> t_evaluer >> t_registre >> t_choisir >> [t_recharger, t_conserver] >> t_bilan
