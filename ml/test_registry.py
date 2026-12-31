"""Tests de ml/registry.py (KAN-28). Donnees fictives et MLflow local : ni Docker ni telechargement."""
import copy
import json

import mlflow
import numpy as np
import pytest

import evaluate as e
import registry as r
import train as t
from test_evaluate import SOUPLE
from test_train import CONFIG, jeu

ESSAIS = "essais-kan28"


@pytest.fixture(scope="module")
def modeles(tmp_path_factory):
    """Une evaluation KAN-27 acceptee par tache, et le run d'un second modele de chaque tache."""
    d = tmp_path_factory.mktemp("kan28")
    for nom, debut, n, graine in (("train", "2026-01-01", 400, 0), ("val", "2026-03-01", 150, 1),
                                  ("test", "2026-05-01", 150, 2)):
        jeu(debut, n, graine).assign(location="station").to_csv(d / f"{nom}.csv", index=False)
    (d / "config26.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    (d / "config27.json").write_text(json.dumps(SOUPLE), encoding="utf-8")
    ancien, uri = mlflow.get_tracking_uri(), f"sqlite:///{(d / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    for nom in [r.DECISIONS, ESSAIS] + [e.TACHES[x][k] for x in r.MODELES for k in ("kan26", "kan27")]:
        mlflow.create_experiment(nom, artifact_location=(d / "artefacts").as_uri())
    entraines = {}
    for tache in r.MODELES:
        entraines[tache] = {c["modele"]: c for c in t.entrainer(tache, d, d / "config26.json", uri)["candidats"]}
        e.evaluer(tache, d, d / "config27.json", uri, d / "evaluation")
    yield d, uri, entraines
    mlflow.set_tracking_uri(ancien)


@pytest.fixture
def registre(modeles, monkeypatch):
    """Registre vide pour chaque test."""
    client = r.connecter(modeles[1])
    for m in client.search_registered_models():
        client.delete_registered_model(m.name)
    return client


def candidat(client, modeles, tache, famille, **remplace):
    """Evaluation KAN-27 fictive pour n'importe quel modele entraine, avec ses vraies mesures."""
    d, _, entraines = modeles
    c = copy.deepcopy(r.lire_evaluation(client, tache))
    run = entraines[tache][famille]
    modele = mlflow.sklearn.load_model(f"runs:/{run['run_id']}/model")
    mesures = r.mesurer_version(modele, run["seuil_decision"], tache, client, run["run_id"], d / "test.csv")
    c |= {"run_id": run["run_id"], "model_uri": f"runs:/{run['run_id']}/model", "model_type": famille,
          "threshold": run["seuil_decision"], "metriques_test": {**mesures, "latence_p95_ms": 1.0}, **remplace}
    del c["run_evaluation"]
    mlflow.set_experiment(ESSAIS)
    with mlflow.start_run() as nouveau:
        mlflow.log_dict(c, "candidat.json")
    return {**c, "run_evaluation": nouveau.info.run_id}


def config(modeles, tmp_path, **remplace):
    chemin = tmp_path / "config.json"
    chemin.write_text(json.dumps({k: {**v, **remplace} for k, v in SOUPLE.items()}), encoding="utf-8")
    return chemin


def soumettre(client, modeles, tache, famille, fichier=None, **remplace):
    r.enregistrer(client, tache, candidat(client, modeles, tache, famille, **remplace))
    return r.promouvoir(client, tache, modeles[0], fichier or modeles[0] / "config27.json")


@pytest.fixture
def deux_versions(registre, modeles, tmp_path):
    """Version 1 remplacee par la version 2 (gain minimal negatif : tout remplacant est accepte)."""
    souple = config(modeles, tmp_path, gain_min_champion=-100)
    for famille in ("regression_lineaire", "random_forest"):
        assert soumettre(registre, modeles, "regression", famille, souple)["decision"] == "promotion"
    return registre


NOM = r.MODELES["regression"][0]


def alias(client, nom=NOM):
    return {a: int(v) for a, v in client.get_registered_model(nom).aliases.items()}


def statuts(client, nom=NOM):
    return {int(v.version): v.tags["statut"] for v in r.versions(client, nom)}


# ---------------------------------------------------------------- enregistrement
@pytest.mark.parametrize("tache", r.MODELES)
def test_enregistrement_et_tracabilite(registre, tache):
    c = r.lire_evaluation(registre, tache)
    v = r.enregistrer(registre, tache, c)
    assert (int(v.version), v.run_id, v.tags["statut"]) == (1, c["run_id"], "candidat")
    assert alias(registre, v.name) == {"candidate": 1}  # enregistrer ne met jamais en service
    params = registre.get_run(v.run_id).data.params
    assert v.tags["sha256_train"] == params["sha256_train"] and v.tags["run_evaluation"] == c["run_evaluation"]
    info = mlflow.models.get_model_info(f"models:/{v.name}/1")
    assert info.signature and info.saved_input_example_info


def test_relancer_ne_cree_pas_de_doublon(registre):
    c = r.lire_evaluation(registre, "regression")
    assert r.enregistrer(registre, "regression", c).version == r.enregistrer(registre, "regression", c).version
    assert len(r.versions(registre, NOM)) == 1


def test_modele_deja_cree_par_airflow(registre):
    nom = r.MODELES["classification"][0]
    registre.create_registered_model(nom)
    r.enregistrer(registre, "classification", r.lire_evaluation(registre, "classification"))
    assert registre.get_registered_model(nom).description


# ---------------------------------------------------------------- promotion et refus
def test_premiere_mise_en_service(registre, modeles):
    res = soumettre(registre, modeles, "regression", "random_forest")
    assert res["decision"] == "promotion" and "premiere" in res["raison"]
    assert alias(registre) == {"champion": 1} and statuts(registre) == {1: "champion"}


def test_refus_sans_champion(registre, modeles):
    res = soumettre(registre, modeles, "classification", "random_forest", accepte=False)
    nom = r.MODELES["classification"][0]
    assert res["decision"] == "refus" and alias(registre, nom) == {} and statuts(registre, nom) == {1: "refuse"}
    with pytest.raises(r.AucunChampion):
        r.charger("classification", tracking_uri=modeles[1])


def test_condition_non_respectee_malgre_accepte(registre, modeles, tmp_path):
    """Les limites sont recalculees : « accepte » seul ne suffit pas."""
    res = soumettre(registre, modeles, "regression", "random_forest", config(modeles, tmp_path, r2_min=2))
    assert res["decision"] == "refus" and "R²" in res["raison"]


def test_metriques_annoncees_fausses(registre, modeles):
    c = candidat(registre, modeles, "regression", "random_forest")
    faux = {**c["metriques_test"], "mae": 0.001}
    assert soumettre(registre, modeles, "regression", "random_forest", metriques_test=faux)["decision"] == "refus"


def test_candidat_moins_bon_que_le_champion(registre, modeles, tmp_path):
    soumettre(registre, modeles, "regression", "random_forest")
    res = soumettre(registre, modeles, "regression", "regression_lineaire",
                    config(modeles, tmp_path, gain_min_champion=100))
    assert res["decision"] == "refus" and "champion" in res["raison"]
    assert alias(registre) == {"champion": 1} and statuts(registre) == {1: "champion", 2: "refuse"}


def test_champion_compare_sur_le_meme_jeu(deux_versions, modeles):
    run = mlflow.search_runs(experiment_names=[r.DECISIONS], output_format="list", max_results=1)[0]
    m, entraines = run.data.metrics, modeles[2]["regression"]
    for prefixe, famille in (("candidat", "random_forest"), ("champion", "regression_lineaire")):
        modele = mlflow.sklearn.load_model(f"runs:/{entraines[famille]['run_id']}/model")
        d = t.charger(modeles[0] / "test.csv")
        assert m[f"{prefixe}_mae"] == pytest.approx(np.abs(modele.predict(d[t.FEATURES].astype(float))
                                                           - d["cible_pm25"]).mean())


def test_versions_precedentes_conservees(deux_versions):
    assert alias(deux_versions) == {"champion": 2} and statuts(deux_versions) == {1: "archive", 2: "champion"}


def test_jeu_de_test_modifie(registre, modeles, tmp_path):
    r.enregistrer(registre, "regression", r.lire_evaluation(registre, "regression"))
    (tmp_path / "test.csv").write_text("autre")
    with pytest.raises(ValueError, match="n'est pas celui"):
        r.promouvoir(registre, "regression", tmp_path, modeles[0] / "config27.json")
    assert alias(registre) == {"candidate": 1}  # aucune decision prise


# ---------------------------------------------------------------- chargement
def test_chargement_par_version_et_par_alias(deux_versions, modeles):
    X = t.charger(modeles[0] / "test.csv")[t.FEATURES].astype(float).head(20)
    v1, infos1 = r.charger("regression", 1, modeles[1])
    champion, infos = r.charger("regression", tracking_uri=modeles[1])
    assert (infos1["version"], infos["version"]) == (1, 2)
    assert infos["model_type"] == "random_forest" and infos["variables"] == t.FEATURES
    np.testing.assert_allclose(champion.predict(X), mlflow.sklearn.load_model(f"models:/{NOM}@champion").predict(X))
    assert not np.allclose(champion.predict(X), v1.predict(X))


def test_seuil_de_decision_transmis(registre, modeles):
    soumettre(registre, modeles, "classification", "random_forest")
    _, infos = r.charger("classification", tracking_uri=modeles[1])
    assert infos["threshold"] == modeles[2]["classification"]["random_forest"]["seuil_decision"]


# ---------------------------------------------------------------- rollback
def test_rollback(deux_versions, modeles):
    res = r.rollback(deux_versions, "regression", "essai")
    assert (res["version"], res["version_retiree"]) == (1, 2)
    assert alias(deux_versions) == {"champion": 1} and statuts(deux_versions) == {1: "champion", 2: "retire"}
    assert r.charger("regression", tracking_uri=modeles[1])[1]["version"] == 1
    with pytest.raises(ValueError, match="pas de version precedente"):
        r.rollback(deux_versions, "regression", "encore")
    assert r.rollback(deux_versions, "regression", "retour", version=2)["version"] == 2


def test_rollback_vers_version_refusee_interdit(registre, modeles, tmp_path):
    soumettre(registre, modeles, "regression", "random_forest")
    soumettre(registre, modeles, "regression", "regression_lineaire", accepte=False)
    with pytest.raises(ValueError, match="ancienne version validee"):
        r.rollback(registre, "regression", "essai", version=2)
    assert alias(registre) == {"champion": 1}


# ---------------------------------------------------------------- Airflow et historique
def test_traitement_automatique_relancable(registre, modeles):
    d, uri, _ = modeles
    un = r.traiter("regression", d, d / "config27.json", uri)
    json.dumps(un)
    assert {"f1_score", "model_type", "threshold", "run_id", "promu"} <= un.keys()
    assert un["promu"] and un["champion"] == 1
    deux = r.traiter("regression", d, d / "config27.json", uri)
    assert deux["decision"] == "deja_jugee" and deux["champion"] == 1 and len(r.versions(registre, NOM)) == 1


def test_version_retiree_jamais_reprise_automatiquement(deux_versions, modeles):
    r.rollback(deux_versions, "regression", "essai")
    c = candidat(deux_versions, modeles, "regression", "random_forest")
    assert r.enregistrer(deux_versions, "regression", c).tags["statut"] == "retire"
    assert alias(deux_versions) == {"champion": 1}


def test_refus_reexamine_apres_nouvelle_evaluation(registre, modeles):
    soumettre(registre, modeles, "regression", "random_forest", accepte=False)
    assert soumettre(registre, modeles, "regression", "random_forest")["decision"] == "promotion"
    assert len(r.versions(registre, NOM)) == 1


def test_historique_des_decisions(deux_versions, modeles, capsys):
    r.rollback(deux_versions, "regression", "erreurs en service")
    r.historique(deux_versions)
    assert "erreurs en service" in capsys.readouterr().out
    run = mlflow.search_runs(experiment_names=[r.DECISIONS], output_format="list", max_results=1)[0]
    assert run.data.tags["decision"] == "rollback"
    assert (run.data.params["champion_avant"], run.data.params["champion_apres"]) == ("2", "1")
