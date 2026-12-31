"""Tests de ml/evaluate.py (KAN-27). Donnees fictives et MLflow local : ni Docker ni telechargement."""
import json

import mlflow
import numpy as np
import pandas as pd
import pytest

import evaluate as e
import train as t
import train_pipeline as tp
from test_train import CONFIG, jeu
from test_train_pipeline import mesures

SOUPLE = {"classification": {"gain_min_pr_auc": -1, "gain_min_f1": -1, "rappel_min": 0, "latence_max_ms": 1e6,
                             "gain_min_champion": 0.01},
          "regression": {"gain_min_mae": -100, "r2_min": -100, "latence_max_ms": 1e6, "gain_min_champion": 0.05}}
SOUPLE["pipeline"] = SOUPLE["classification"]
IMPOSSIBLE = {k: {**v, "latence_max_ms": -1} for k, v in SOUPLE.items()}


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """Donnees fictives et modeles KAN-26 deja entraines dans un MLflow local."""
    d = tmp_path_factory.mktemp("kan27")
    for nom, debut, n, graine in (("train", "2026-01-01", 400, 0), ("val", "2026-03-01", 150, 1),
                                  ("test", "2026-05-01", 150, 2)):
        jeu(debut, n, graine).assign(location="station").to_csv(d / f"{nom}.csv", index=False)
    (d / "config26.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    (d / "souple.json").write_text(json.dumps(SOUPLE), encoding="utf-8")
    (d / "impossible.json").write_text(json.dumps(IMPOSSIBLE), encoding="utf-8")
    ancien, uri = mlflow.get_tracking_uri(), f"sqlite:///{(d / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    for nom in (x[k] for x in e.TACHES.values() for k in ("kan26", "kan27")):
        mlflow.create_experiment(nom, artifact_location=(d / "artefacts").as_uri())
    for tache in t.EXPERIENCES:
        t.entrainer(tache, d, d / "config26.json", uri)
    tp.entrainer_pipeline(mesures(), d / "pipeline", d / "config26.json", uri)
    yield d
    mlflow.set_tracking_uri(ancien)


def lancer(base, tache="classification", config="souple.json", donnees=None, sortie="evaluation"):
    return e.evaluer(tache, donnees or base, base / config, f"sqlite:///{(base / 'mlflow.db').as_posix()}",
                     base / sortie)


@pytest.fixture(scope="module")
def classification(base):
    return lancer(base)


def test_choix_fait_sur_la_validation(base, classification):
    v = pd.read_csv(base / "evaluation/classification/comparaison_validation.csv", index_col="modele")
    assert set(v.index) == {"baseline_persistance", "regression_logistique", "random_forest"}
    assert classification["model_type"] == v.drop("baseline_persistance")["pr_auc"].idxmax()


def test_seul_le_modele_choisi_voit_le_test(base, classification):
    r = pd.read_csv(base / "evaluation/classification/resultats_test.csv")
    assert set(r["modele"]) == {"baseline_persistance", classification["model_type"]}


def test_aucun_modele_accepte_donc_test_non_lu(base, tmp_path):
    for nom in ("train.csv", "val.csv"):  # test.csv volontairement absent
        (tmp_path / nom).write_bytes((base / nom).read_bytes())
    r = lancer(base, config="impossible.json", donnees=tmp_path, sortie="refus")
    assert r["accepte"] is False and r["model_type"] is None and r["run_id"] is None


def test_donnees_modifiees_refusees(base, tmp_path):
    for nom in ("train.csv", "test.csv"):
        (tmp_path / nom).write_bytes((base / nom).read_bytes())
    pd.read_csv(base / "val.csv").iloc[:-5].to_csv(tmp_path / "val.csv", index=False)
    with pytest.raises(ValueError, match="a change depuis"):
        lancer(base, donnees=tmp_path)


def test_runs_non_comparables_refuses(base):
    runs = e.lire_candidats("classification")
    runs["random_forest"].data.params["sha256_val"] = "autre"
    with pytest.raises(ValueError, match="non comparables"):
        e.verifier_comparables(runs, {j: base / f"{j}.csv" for j in ("train", "val")})


def test_chevauchement_refuse(base):
    val = t.charger(base / "val.csv")
    with pytest.raises(ValueError, match="chevauchent"):
        e.verifier_fuites(val, val)


def test_analyse_des_erreurs():
    #        vrai positif, faux negatif (debut), faux positif, vrai negatif
    d = pd.DataFrame({"datetime": pd.date_range("2026-01-01", periods=4, freq="h"), "location": "s",
                      "pm25": [50.0, 20.0, 40.0, 10.0], "cible_pm25": [60.0, 38.0, 30.0, 10.0]})
    m, erreurs = e.analyser(d, t.cible(d, "classification", 35.4), np.array([0.9, 0.1, 0.8, 0.2]), 0.5, 35.4)
    assert [m[k] for k in ("vrais_positifs", "faux_negatifs", "faux_positifs", "vrais_negatifs")] == [1, 1, 1, 1]
    assert m["debuts_episode"] == 1 and m["rappel_debut_episode"] == 0 and m["rappel_episode_en_cours"] == 1
    assert m["part_fn_proches_seuil"] == 1 and m["part_fp_proches_seuil"] == 0
    assert list(erreurs["erreur"]) == ["faux négatif", "faux positif"]


def test_conditions_acceptation():
    ref = {"pr_auc": 0.40, "f1_score": 0.50}
    bon = {"pr_auc": 0.50, "f1_score": 0.55, "recall": 0.6, "latence_p95_ms": 10}
    c = json.loads((t.DOSSIER / "config_kan27.json").read_text(encoding="utf-8"))["classification"]
    assert all(x["respectee"] for x in e.conditions("classification", bon, ref, c))
    for defaut in ({"pr_auc": 0.41}, {"f1_score": 0.49}, {"recall": 0.4}, {"latence_p95_ms": 500}):
        assert not all(x["respectee"] for x in e.conditions("classification", {**bon, **defaut}, ref, c))


def test_scores_egaux_a_un_arrondi_pres():
    c = {"gain_min_pr_auc": 0.0, "gain_min_f1": 0.0, "rappel_min": 0.5, "latence_max_ms": 100}
    m = {"pr_auc": 1 - 1e-16 * 2, "f1_score": 1.0, "recall": 1.0, "latence_p95_ms": 1}
    assert all(x["respectee"] for x in e.conditions("classification", m, {"pr_auc": 1.0, "f1_score": 1.0}, c))


def test_comparaison_au_champion():
    c, champion = SOUPLE["classification"], {"pr_auc": 0.50, "f1_score": 0.50}
    assert e.bat_champion("classification", champion, None, c)
    assert e.bat_champion("classification", {"pr_auc": 0.55, "f1_score": 0.52}, champion, c)
    assert not e.bat_champion("classification", {"pr_auc": 0.505, "f1_score": 0.52}, champion, c)
    assert not e.bat_champion("classification", {"pr_auc": 0.55, "f1_score": 0.45}, champion, c)


def test_resultat_pour_airflow_et_registre(classification):
    json.dumps(classification)
    assert {"f1_score", "model_type", "threshold", "run_id", "accepte"} <= classification.keys()
    assert classification["f1_score"] == classification["metriques_test"]["f1_score"]
    mlflow.sklearn.load_model(classification["model_uri"])


def test_mlflow_metriques_et_artefacts(classification):
    client = mlflow.MlflowClient()
    fichiers = {a.path for a in client.list_artifacts(classification["run_evaluation"])}
    assert {"comparaison_validation.csv", "resultats_test.csv", "candidat.json", "erreurs_test.csv",
            "courbes_precision_rappel_validation.png", "matrices_confusion_validation.png",
            "matrices_confusion_test.png"} <= fichiers
    enfants = mlflow.search_runs(experiment_names=[e.TACHES["classification"]["kan27"]], output_format="list",
                                 filter_string=f"tags.mlflow.parentRunId = '{classification['run_evaluation']}'")
    assert sorted(r.data.tags["jeu"] for r in enfants) == ["test"] * 2 + ["validation"] * 3
    assert all({"accuracy", "precision", "recall", "f1_score", "pr_auc", "latence_p95_ms"} <= r.data.metrics.keys()
               for r in enfants)


def test_regression(base):
    r = lancer(base, "regression")
    assert r["accepte"] and {"mae", "rmse", "r2", "gain_mae_bas"} <= r["metriques_test"].keys()


def test_pipeline_jamais_promu(base):
    r = lancer(base, "pipeline")
    assert r["controle_technique"] == "reussi" and r["accepte"] is False
    assert r["model_type"] == "regression_logistique"  # scores egaux : le plus simple


def test_variables_inattendues_refusees(classification):
    run = mlflow.MlflowClient().get_run(classification["run_id"])
    with pytest.raises(ValueError, match="variables inattendues"):
        e.charger_modele(run, ["pm25"])


def test_relancer_ne_change_rien(base, classification):
    bis = lancer(base, sortie="bis")
    assert bis["test_deja_utilise_par"] == 0  # meme modele : le test reste independant
    assert bis["run_id"] == classification["run_id"] and bis["f1_score"] == classification["f1_score"]
