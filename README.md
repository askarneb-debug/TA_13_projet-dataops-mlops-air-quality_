# Projet intégrateur DataOps & MLOps — Qualité de l’air

## 1. Présentation

**Sujet :** Plateforme de détection d’anomalies en temps réel pour la qualité de l’air

- **Master :** Intelligence Artificielle Embarquée (MIAE)
- **Module :** DataOps & MLOps
- **Groupe :** TA_13
- **Encadrante :** Pr. Yasmine LAMARI ([@ylamari-tech](https://github.com/ylamari-tech))
- **État :** en cours de développement
- **Calendrier de réalisation :** 2 semaines (14 jours)

Le projet vise à développer une plateforme de surveillance de la qualité de l’air capable de collecter des données de capteurs IoT en streaming, de les nettoyer et de les stocker, de détecter des anomalies, d’entraîner et de déployer des modèles d’intelligence artificielle, puis de visualiser les résultats.

## 2. Équipe et responsabilités

| Étudiant | GitHub | Responsabilité principale |
|---|---|---|
| Boubker | [boubker-dev](https://github.com/boubker-dev) | Infrastructure Docker, GitHub, simulation IoT et ingestion Kafka |
| Abdelaaziz | [azzi-abdelaaziz](https://github.com/azzi-abdelaaziz) | ETL Streaming, qualité des données, anomalies et PostgreSQL |
| Abdennasser | [ABDENNASSER1996](https://github.com/ABDENNASSER1996) | Orchestration Airflow, DAGs, sensors, backfill et alertes |
| Brahim | [brahimaskarne](https://github.com/brahimaskarne) | Machine Learning, MLflow et API FastAPI |
| Hamid | [hamid-gouaazri](https://github.com/hamid-gouaazri) | Tableaux de bord, coordination du rapport et de la soutenance |

Tous les membres participent aux tests d’intégration, à la documentation de leurs contributions et à la démonstration finale.

## 3. Architecture cible

```mermaid
flowchart TD
    A["Capteurs IoT simules"] --> B["Kafka : raw_data"]
    B --> C["ETL Streaming : Python / Spark"]
    C --> D["Kafka : processed_data"]
    C --> E["Kafka : anomalies"]
    C --> F["PostgreSQL"]
    F --> G["Entrainement et evaluation ML"]
    G --> H["MLflow Tracking et Registry"]
    H --> I["FastAPI"]
    F --> J["Tableaux de bord"]
    H -.-> J
    K["Apache Airflow"] -.-> G
    K -.-> F
    K -.-> J
    F -.-> L["Data Catalog optionnel"]
```

### Flux de données et cycle de vie ML

```text
Capteurs IoT simulés (Python)
            |
            v
Kafka : raw_data
            |
            v
ETL Streaming (Python / Spark)
   |        |                  |
   |        |                  +--> Kafka : anomalies
   |        +---------------------> Kafka : processed_data
   v
PostgreSQL : mesures, anomalies, historique
   |                           |
   v                           v
Entraînement et évaluation     Tableaux de bord
   |                           (qualité de l'air)
   v
MLflow Tracking et Registry
   |
   v
FastAPI : modèle en production
```

**Orchestration :** Apache Airflow pilote les traitements batch, les contrôles de qualité et le cycle de vie des modèles, sans remplacer le traitement streaming continu.

**Supervision :** les tableaux de bord présenteront également les métriques ML (MLflow) et DataOps (Airflow et ETL).

**Catalogue de données (optionnel) :** documentation des sources, de la lignée et des indicateurs de qualité.

Le déploiement local des services reposera sur Docker Compose.

## 4. Phases de réalisation et planning sur deux semaines

Le sujet pédagogique propose quatre phases sur sept semaines. Le délai restant étant de 14 jours, les cinq étudiants travailleront en parallèle. Le planning suivant est un objectif interne de réalisation, sans modification des exigences du sujet.

### Travaux prévus par phase

| Phase du sujet | Travaux prévus |
|---|---|
| 1 — Ingestion et ETL Streaming | Simuler les capteurs ; créer les topics `raw_data`, `processed_data`, `anomalies` ; nettoyer et valider les mesures ; calculer les métriques et détecter les anomalies ; stocker les données dans PostgreSQL (streaming et batch quotidien). |
| 2 — Orchestration Airflow | DAG quotidien, sensors de disponibilité et de fin de traitement attendu, backfill, alertes e-mail ou Slack et déploiement conditionnel du modèle. |
| 3 — Cycle de vie ML | Expérimenter plusieurs modèles, suivre paramètres/métriques/artefacts avec MLflow Tracking, gérer les versions et les promotions du modèle avec MLflow Registry (Staging → Production, selon le sujet), intégrer MLflow à Airflow via un opérateur personnalisé, exposer le modèle de production avec FastAPI. |
| 4 — Data Catalog et visualisation | Tableaux de bord de qualité de l’air, performance/dérive ML et métriques DataOps. Catalogue optionnel : sources, lignée, complétude et fraîcheur des données. |

### Planning opérationnel

| Période | Boubker | Abdelaaziz | Abdennasser | Brahim | Hamid |
|---|---|---|---|---|---|
| J1–J2 | GitHub, Docker Compose, Kafka, PostgreSQL, contrat JSON | Schéma SQL, contrat ETL, tests sur échantillons | Environnement Airflow et structure du DAG | Dataset simulé, stratégie d’évaluation | Structure du rapport et préparation Metabase |
| J3–J6 | Simulateur IoT et Producer Kafka | Consumer, nettoyage, métriques, anomalies, stockage | DAG quotidien, sensors, validation des données | Régression logistique, Random Forest et MLflow Tracking | Tableaux de bord de qualité de l’air |
| J7 | Première intégration | Première intégration | Première intégration | Première intégration | Première démonstration |
| J8–J10 | Intégration Docker et tests | Tests ETL, batch et validation des attentes Spark | Backfill, alertes et opérateur MLflow personnalisé | Registry, promotion conditionnelle et API FastAPI | Tableaux de bord ML et DataOps |
| J11–J12 | Tests de bout en bout et corrections | Tests et métriques réelles | Tests des DAGs et des échecs | Évaluation du modèle et tests API | Assemblage du rapport et vérification des résultats |
| J13–J14 | Stabilisation | Validation finale | Validation finale | Validation finale | Finalisation des livrables et répétition collective |

Le DAG quotidien suivra la séquence : extraction des données → validation de leur qualité → entraînement → évaluation → comparaison avec le modèle en production → déploiement uniquement si le nouveau modèle est meilleur.

Les priorités sont la chaîne fonctionnelle de bout en bout, les exigences du sujet, les tests et la documentation d’installation. Le catalogue optionnel et les autres pistes ML (prédiction H+1, clustering) seront abordés selon le temps disponible. L’ETL peut démarrer en Python, mais les scripts Spark mentionnés dans les livrables restent à traiter ou à clarifier auprès de l’encadrante. Chaque membre documentera sa contribution et participera à la soutenance de 20 minutes.

## 5. Données et modélisation

Les données initiales seront générées par des capteurs IoT simulés, selon le schéma proposé dans le sujet : `sensor_id`, `timestamp`, `location` (`lat`, `lon`), `measurements` (`pm2_5`, `pm10`, `no2`, `o3`, `temperature`, `humidity`) et `status`.

Le premier objectif ML retenu est la classification binaire Normal/Anomalie. La prédiction du niveau de pollution à H+1 et le clustering des capteurs sont d’autres pistes proposées dans le sujet. Les données réelles OpenAQ et les données européennes sont optionnelles.

## 6. Technologies prévues

- **DataOps :** Python, Apache Kafka, Spark Structured Streaming ou Python pour l’ETL, PostgreSQL, Apache Airflow.
- **MLOps :** Scikit-learn, MLflow, FastAPI ; XGBoost selon les expérimentations.
- **Infrastructure :** Docker, Docker Compose, Git, GitHub.
- **Visualisation :** Metabase (choix proposé par l’équipe).
- **Documentation :** Markdown, LaTeX (Overleaf), GitHub Issues et Pull Requests.

## 7. Installation et démarrage

### Prérequis de développement

Git, Python 3.11, Docker avec Docker Compose ; sous Windows, WSL2 et Docker Desktop. VS Code est recommandé.

### Cloner le dépôt

```bash
git clone https://github.com/boubker-dev/TA_13_projet-dataops-mlops-air-quality_.git
cd TA_13_projet-dataops-mlops-air-quality_
```

### Vérifier Docker

```bash
docker --version
docker compose version
docker run --rm hello-world
```

Le test Hello World a été validé sur la machine principale de Boubker. Les instructions de configuration des variables d’environnement, de lancement des services et de tests seront ajoutées après validation du fichier Docker Compose. Les mots de passe et tokens ne doivent jamais être publiés dans le dépôt.

## 8. Collaboration et état d’avancement

Le dépôt GitHub et les accès des collaborateurs sont configurés, y compris celui de l’encadrante. L’environnement Docker de la machine principale est opérationnel. Les services du projet ne sont pas encore déployés.

Branches prévues : `main` (version stable), `develop` (intégration) et branches `feature/*` pour les contributions. Les changements seront intégrés au moyen de Pull Requests. Les tâches et les difficultés pourront être suivies dans GitHub Issues. Les deux ordinateurs de Boubker seront synchronisés via GitHub ; les fichiers locaux et les volumes Docker ne sont pas synchronisés automatiquement.

## 9. Livrables attendus

- **Code et infrastructure :** repository GitHub, DAGs Airflow complets, scripts Spark/MLflow, Docker Compose, documentation d’installation et suivi de la communication.
- **Rapport technique LaTeX :** page de garde, table des matières, liste des figures, texte justifié, architecture détaillée, justification des choix, métriques réelles de performance (latence, précision, etc.) et pistes d’amélioration. Les captures d’écran utiles seront conservées séparément pour le rapport technique.
- **Présentation :** soutenance de 20 minutes et démonstration en direct ou vidéo, accompagnées du rapport détaillé.

## 10. Références

- Sujet de la Pr. Yasmine LAMARI : Projet Intégrateur Master DataOps/MLOps.
- [OpenAQ](https://openaq.org/) — [exemple de station mentionné dans le sujet](https://explore.openaq.org/locations/3847229).
- [Apache Airflow avec Docker](https://airflow.apache.org/docs/apache-airflow/stable/howto/docker-compose/index.html).
- [MLflow — tutoriels](https://mlflow.org/docs/latest/tutorials-and-examples/index.html).
- [Apache Spark Structured Streaming](https://spark.apache.org/docs/latest/structured-streaming-programming-guide.html).
