# KAN-28 - Registre des modèles (MLflow Model Registry)

## En bref
| Modèle enregistré | Contenu | Décision |
|---|---|---|
| `air_quality_pm25_forecaster` | Random Forest, PM2.5 dans une heure | Accepté par KAN-27 : promu, alias `champion` |
| `air_quality_anomaly_detector` | Random Forest, risque d'anomalie dans une heure | Refusé par KAN-27 (gain de PR-AUC de 0,029 au lieu de 0,05) : enregistré, jamais mis en service |

Le contrôle technique sur les données simulées (PostgreSQL) n'est pas enregistré : KAN-27 ne le promeut jamais.

## Utilisation
MLflow doit tourner sur http://localhost:5000 et contenir les résultats de KAN-26 et KAN-27.
```
python -m pytest ml/test_registry.py -v
python ml/registry.py verifier
python ml/registry.py enregistrer
python ml/registry.py promouvoir
python ml/registry.py etat
```

| Commande | Effet |
|---|---|
| `verifier` | MLflow répond, les modèles se chargent, signature et exemple d'entrée sont présents |
| `enregistrer` | Crée la version et lui donne l'alias `candidate`. Ne met rien en service |
| `promouvoir` | Contrôle la version candidate, puis la promeut ou la refuse |
| `auto` | Les deux étapes précédentes à la suite (pour Airflow) |
| `etat` | Versions, alias et statuts |
| `historique` | Toutes les décisions, avec leur raison |
| `charger --tache regression [--version 1]` | Charge le champion, ou une version précise, et fait une prévision |
| `rollback --tache regression --raison "..." [--version 1]` | Remet en service une ancienne version |

Option commune : `--tache classification|regression`.

| Fichier | Rôle |
|---|---|
| `ml/registry.py` | Enregistrement, contrôle, promotion, rollback, chargement |
| `ml/test_registry.py` | 20 tests fonctionnels, sans Docker ni téléchargement |
| `ml/config_kan27.json` | Limites d'acceptation, communes à KAN-27 et KAN-28 |

## Convention
- **Nom** : `air_quality_<usage>`, un modèle enregistré par usage. L'algorithme n'est pas dans le nom, car il peut changer d'une version à l'autre. `air_quality_anomaly_detector` est le nom déjà utilisé par l'opérateur Airflow (KAN-22).
- **Version** : numéro donné par MLflow (1, 2, 3...). Un même entraînement ne crée jamais deux versions.
- **Alias** : `candidate` = version en attente de décision ; `champion` = version en service. Après la décision, `candidate` est retiré.

| Tag d'une version | Contenu |
|---|---|
| `statut` | `candidat`, `champion`, `refuse`, `archive` (remplacé par un meilleur), `retire` (rollback) |
| `validation` | `en_attente`, `reussie`, `echouee` |
| `raison`, `decision_le`, `run_decision` | Pourquoi, quand, et le run MLflow de la décision |
| `algorithme`, `cible`, `seuil_decision`, `code_version` | Comment utiliser et reproduire le modèle |
| `run_evaluation`, `test_*` | Évaluation KAN-27 et métriques sur le test |
| `sha256_train`, `sha256_val`, `sha256_test` | Empreintes des jeux de données |
| `champion_precedent` | Version remplacée, utilisée par le rollback |

Le run d'entraînement (KAN-26) est lié à la version par MLflow, et les hyperparamètres sont dans la description.

## Staging et Production
Le sujet demande des transitions Staging vers Production. MLflow a déclaré ces stages obsolètes depuis la version 2.9 et recommande les alias et les tags. Nous les utilisons, avec la même logique :

| Sujet | Ici |
|---|---|
| Staging | alias `candidate` |
| Production | alias `champion` |
| Archived | tag `statut` = `archive` ou `retire` |

## Conditions de promotion
Toutes sont obligatoires :
1. `accepte = true` dans l'évaluation KAN-27, lue dans MLflow ;
2. chaque condition de KAN-27 est respectée, sur la validation et sur le test. Celles du test sont recalculées avec les limites de `config_kan27.json` ;
3. signature et exemple d'entrée présents ;
4. le modèle du registre redonne le score annoncé par KAN-27 sur `test.csv` ;
5. s'il existe un champion, le candidat le bat sur le même `test.csv` : au moins 0,05 µg/m³ de MAE en moins, ou 0,01 de PR-AUC en plus sans perte de F1.

- **Refus** : le champion reste en place. Sans champion, rien n'est mis en service.
- **Première mise en service** : sans champion, les conditions 1 à 4 suffisent.
- **Jeu de test différent de celui de KAN-27** : le script s'arrête, sans décision.
- **Modèle refusé** : il n'est rejugé que si KAN-27 est relancé. Une version retirée par un rollback ne revient jamais automatiquement.

## Rollback
```
python ml/registry.py rollback --tache regression --raison "erreurs en hausse"
```
Le champion précédent reprend l'alias, et la version retirée est conservée. Seule une version déjà passée en service est acceptée. Le modèle est chargé avant la bascule, pour vérifier qu'il fonctionne encore. Avec une seule version, il n'y a pas de retour possible et la commande le dit.

## Traçabilité et stockage
- Chaque promotion, refus ou rollback est un run de l'expérience `kan28-decisions`, avec `decision.json` (contrôles, mesures, champion avant et après).
- Le registre est dans la base PostgreSQL `mlflow`, les fichiers des modèles dans le volume Docker `mlflow_artifacts` (KAN-24). `docker compose down` les conserve ; `docker compose down -v` les efface.

## Pour Airflow (KAN-22)
- `registry.traiter("regression")` enregistre et juge le dernier modèle évalué. Le relancer est sans danger. Le dictionnaire renvoyé contient `promu`, `decision`, `raison`, `version`, `champion`, et les clés lues par `MLflowRegistryOperator` (`model_type`, `threshold`, `f1_score`, `run_id`).
- `MLflowRegistryOperator` ne crée pas de version et décide avec F1 ≥ 0,75 seulement. Il reste à lui faire suivre `promu`.
- Le conteneur Airflow n'a aujourd'hui ni le dossier `ml/`, ni mlflow, ni scikit-learn. Il faudra les ajouter pour appeler `traiter`. Sans eux, il peut déjà lire le champion : `GET /api/2.0/mlflow/registered-models/alias?name=air_quality_pm25_forecaster&alias=champion`.

## Pour FastAPI (KAN-29)
```python
from registry import AucunChampion, charger
modele, infos = charger("regression")   # version, variables, seuil de décision, run_id
modele.predict(tableau[infos["variables"]])
```
`charger("classification")` lève `AucunChampion` tant qu'aucun modèle n'est validé : l'API doit alors répondre « indisponible ». Le modèle est chargé une fois : après une promotion ou un rollback, il faut le recharger.

## Limites
- Il n'y a qu'une version par modèle pour l'instant. Le remplacement d'un champion et le rollback sont prouvés par les tests, sur des données fictives.
- Le même jeu de test sert à chaque comparaison avec le champion : pour un nouveau modèle, il vaut mieux des données plus récentes.
- Les modèles sont au format cloudpickle : ne charger que les nôtres.
