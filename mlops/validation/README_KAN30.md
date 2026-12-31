# KAN-30 - Validation du cycle de vie Machine Learning

## En bref
- `mlops/validation/valider.py` exécute 43 contrôles sur les services en marche, de la préparation des données à l'API, et écrit un rapport.
- Le DAG Airflow `ml_lifecycle` lance l'entraînement, l'évaluation, la décision de promotion et le rechargement de l'API.
- Un contrôle est **OK**, **ÉCHEC** ou **NON VÉRIFIÉ** (service arrêté, exécution absente). Un contrôle non vérifié n'est jamais compté comme réussi.
- Le modèle en service n'est jamais modifié par la validation : promotion, refus et rollback sont testés avec un registre d'essai, sur le même serveur MLflow.

## Architecture de la phase MLOps
```mermaid
flowchart LR
  subgraph donnees[Données]
    OA[OpenAQ] --> PREP[prepare_data.py<br/>KAN-25]
    SIM[Simulateur IoT] --> K[(Kafka)] --> SP[Spark] --> PG[(PostgreSQL)]
    OA --> FLUX[Flux rejoué<br/>KAN-29] --> K
    K --> SUIVI[flux_openaq.py suivre] --> PG
  end
  subgraph airflow[Airflow : DAG ml_lifecycle]
    ENT[entrainer<br/>KAN-26] --> EVA[evaluer<br/>KAN-27] --> REG[registre<br/>KAN-28] --> REC[recharger_api]
  end
  PREP --> ENT
  ENT & EVA & REG <--> ML[(MLflow<br/>Tracking et Registry)]
  ML -- alias champion --> API[FastAPI<br/>KAN-29]
  REC --> API
  PG --> API
  ML --> TB[Tableau de bord<br/>KAN-34]
```

| Service | Adresse | Fichier Compose |
|---|---|---|
| MLflow | http://localhost:5000 | `mlops/docker-compose.yml` |
| API | http://localhost:8000/docs | `mlops/docker-compose.yml` |
| Airflow | http://localhost:8080 | `docker-compose.yml` + `mlops/airflow/docker-compose.airflow-ml.yml` |
| Kafka, PostgreSQL | localhost:9092, localhost:5432 | `docker-compose.yml` |

## Déploiement
Les commandes partent de la racine du dépôt. Lancer MLflow et l'API en premier : ils créent le réseau que rejoint Airflow.
```
docker compose -f mlops/docker-compose.yml up -d --build
docker compose -f docker-compose.yml -f mlops/airflow/docker-compose.airflow-ml.yml up -d --build
```
Le second fichier complète le `docker-compose.yml` principal sans le modifier. Il donne au planificateur Airflow :
- une image avec un environnement Python séparé (`/opt/ml/venv`), car Airflow 2.10 impose des versions trop anciennes pour MLflow 3 ;
- le dossier `ml/`, en lecture seule ;
- le réseau de MLflow et de l'API.

**Attention** : un simple `docker compose up -d` remet l'image Airflow d'origine, et le DAG `ml_lifecycle` échoue alors.

## DAG `ml_lifecycle`
`verifier_services` → `entrainer` → `evaluer` → `registre` → `recharger_api` (promotion) ou `conserver_champion` (refus) → `bilan`

| Paramètre | Rôle |
|---|---|
| `tache` | `regression` (PM2.5 dans une heure) ou `classification` (anomalie dans une heure) |
| `essai` | Décision prise dans un registre d'essai (`essai_airflow_...`) : le modèle en service ne change pas |

- Lancement manuel, sans horaire : le jeu OpenAQ ne change pas chaque jour.
- La décision vient de `ml/registry.py`, avec les conditions de KAN-27 et KAN-28, et non d'un simple seuil sur F1.
- Réentraîner sur les mêmes données donne le même modèle : il est refusé, car il ne bat pas le champion d'au moins 0,05 µg/m³. C'est le comportement voulu.
- En cas d'échec, l'alerte de KAN-21 est appelée (Slack, e-mail, table `airflow_alert_logs`). Les variables Slack et SMTP ne sont pas transmises aux conteneurs par le `docker-compose.yml` actuel : l'alerte y est donc enregistrée avec le statut `SIMULATED`.

## Procédure de validation
1. Lancer les services (ci-dessus) et le flux OpenAQ de KAN-29.
2. Dans Airflow, activer `ml_lifecycle` et le lancer trois fois : avec `essai` (promotion), encore avec `essai` (refus), puis sans `essai`.
3. **Panne** : `docker compose -f mlops/docker-compose.yml stop mlflow`, lancer le DAG, attendre l'échec, puis `docker compose -f mlops/docker-compose.yml start mlflow`.
4. Lancer `air_quality_daily_pipeline` pour un jour qui contient des mesures.
5. `python mlops/validation/valider.py`
6. **Redémarrage** : recréer les conteneurs avec `docker compose -f mlops/docker-compose.yml up -d --force-recreate` et `docker compose up -d --force-recreate postgres`, puis relancer `python mlops/validation/valider.py --partie infrastructure`. Seuls les volumes sont gardés.

Le rapport est dans `preuves/kan30/rapport.md` et dans l'expérience MLflow `kan30-validation`. Tests du script : `python -m pytest mlops/validation/test_validation.py -v`.

## Plan de validation
| Partie du ticket | Ce qui est vraiment vérifié |
|---|---|
| 1. Infrastructure | Les 5 services répondent, topics Kafka, variables, données et modèles conservés après redémarrage |
| 2. Données | Qualité, ordre des jeux, étiquettes, préparation relancée à l'identique, aucune variable changée quand on supprime le futur |
| 3. Entraînement | Paramètres, métriques, artefacts et modèles dans MLflow, empreintes des données, modèle réentraîné avec le même score |
| 4. Évaluation | Scores recalculés sur le test, matrice de confusion, critères d'acceptation réappliqués |
| 5. Registre | Champion relié à ses expériences ; sur le registre d'essai : promotion, refus, remplacement, rollback, décisions tracées |
| 6. Airflow | Exécutions réelles du DAG, promotion et refus, panne avec alerte, opérateur KAN-22 |
| 7. API | Version du champion, même valeur que le modèle appelé directement, refus des données invalides, latence, panne de MLflow |
| 8. Global | Kafka → PostgreSQL → modèle → API, résultats pour les tableaux de bord, recherche de secrets |

## Résultats
Validation du 28/12/2026 à 23:22 sur le PC de développement (133 s) : **43 contrôles réussis sur 43**.

| Partie | Contrôles réussis | À retenir |
|---|---|---|
| 1. Infrastructure | 7 | 137 runs MLflow, 10 000 mesures et le champion conservés après avoir recréé les conteneurs |
| 2. Données | 5 | 42 242 lignes, préparation identique, aucune fuite du futur |
| 3. Entraînement | 5 | Modèle réentraîné : MAE de 2,5756 sur la validation, comme dans MLflow |
| 4. Évaluation | 5 | Scores recalculés identiques ; régression acceptée, classification refusée |
| 5. Registre | 8 | Promotion, refus, remplacement et rollback suivis par le chargeur de l'API |
| 6. Airflow | 4 | Promotion d'essai, refus sur le vrai registre, panne de MLflow détectée |
| 7. API | 6 | Même valeur que le modèle (34,4 µg/m³), réponse en 29 ms (médiane), 51 ms (p95) |
| 8. Global | 3 | Prévision pour les 3 stations depuis Kafka, aucun secret trouvé |

## Performances des modèles
Sur le jeu de test (KAN-27) :

| Tâche | Modèle | Scores | Décision |
|---|---|---|---|
| PM2.5 à H+1 | Référence « comme maintenant » | MAE 5,03, RMSE 10,52, R² 0,612 | |
| PM2.5 à H+1 | **Random Forest** | MAE 4,81, RMSE 9,98, R² 0,651 | **Champion** |
| Anomalie à H+1 | Référence « comme maintenant » | Accuracy 0,929, Precision 0,716, Recall 0,716, F1 0,716 | |
| Anomalie à H+1 | Random Forest | Accuracy 0,931, Precision 0,702, Recall 0,772, F1 0,735 | Refusé (gain de PR-AUC de 0,029, 0,05 exigé) |

Matrice de confusion du modèle refusé : 609 anomalies trouvées, 180 ratées, 259 fausses alertes, 5 281 heures normales reconnues.

## Anomalies trouvées et corrections
| Anomalie | Correction |
|---|---|
| L'opérateur MLflow d'Airflow (KAN-22) échouait avec `HTTP 400` dès que MLflow était joignable : les métriques étaient envoyées sans horodatage. Jusqu'ici, MLflow n'était pas joignable et le mode dégradé cachait l'erreur. | Horodatage ajouté dans `airflow/plugins/mlflow_operator.py`. Le run est aussi marqué comme terminé. |
| Airflow et MLflow étaient sur deux réseaux Docker différents. | `mlops/airflow/docker-compose.airflow-ml.yml` relie le planificateur au réseau de MLflow. |
| Un modèle entraîné dans Airflow avait une version de code « inconnue », car le conteneur n'a pas de dépôt git. | `ml/train.py` enregistre alors une empreinte des scripts. |

## Limites
- **Anomalies** : aucun modèle n'est validé, donc `/predict` répond 503. Son fonctionnement est prouvé par les tests de KAN-29, avec un modèle fictif.
- **DAG quotidien (KAN-18)** : `air_quality_daily_pipeline` garde sa propre règle (F1 ≥ 0,75) et n'enregistre pas de version de modèle. C'est `ml_lifecycle` qui décide de la mise en service.
- **DAG `catalog_metadata_pipeline`** : il ne se charge pas dans Airflow, car le dossier `dataops/` n'est pas dans le conteneur. À corriger dans le `docker-compose.yml` principal, hors de la phase MLOps.
- **Données** : 3 stations, et un flux OpenAQ rejoué, pas en direct. Les données du simulateur ne permettent pas de prévision.
- **Mot de passe** : celui de la base MLflow, dans `mlops/.env` d'un poste, est un simple mot. Cette base n'est pas ouverte hors de Docker et le fichier n'est pas sur GitHub, mais il faudrait le changer avant un vrai déploiement.
- **Jeu de test** : il a déjà servi à plusieurs évaluations. Un nouveau modèle devrait être jugé sur des données plus récentes.
