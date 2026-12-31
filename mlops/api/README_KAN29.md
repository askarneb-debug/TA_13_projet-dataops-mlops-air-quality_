# KAN-29 - API de prédiction (FastAPI)

## En bref
L'API charge les modèles `champion` du registre MLflow (KAN-28) et prévoit la qualité de l'air **une heure à l'avance**.

| Prévision | Adresse | Situation actuelle |
|---|---|---|
| Concentration de PM2.5 | `POST /predict/pm25` | Disponible : `air_quality_pm25_forecaster` version 1 |
| Anomalie ou Normal | `POST /predict` | Répond 503 : le modèle a été refusé par KAN-27, aucun champion |

L'API n'utilise jamais un modèle non validé à la place du champion. Dès qu'un modèle d'anomalie sera promu, `/predict` fonctionnera sans changer le code. Les tests le vérifient avec un modèle fictif.

## Lancer
Avec Docker, MLflow et l'API ensemble :
```
cd mlops
docker compose up -d --build api
docker compose ps
```
Sans Docker pour l'API (MLflow doit tourner sur http://localhost:5000), depuis la racine du dépôt :
```
python -m uvicorn main:app --app-dir mlops/api --port 8000
```
Documentation interactive (Swagger UI) : http://localhost:8000/docs. L'exemple y est déjà rempli : *Try it out*, puis *Execute*.

## Adresses
| Adresse | Rôle | Codes |
|---|---|---|
| `GET /health` | L'API fonctionne | 200 |
| `GET /ready` | Au moins un modèle est chargé. `?tache=regression` ou `?tache=classification` pour un modèle précis | 200, 503 |
| `GET /model` | Version, algorithme, variables, run MLflow et dernier problème de chaque modèle | 200 |
| `POST /model/reload` | Relit tout de suite l'alias `champion` | 200 |
| `POST /predict/pm25` | PM2.5 dans une heure, et niveau bon, moyen ou mauvais | 200, 422, 503 |
| `POST /predict` | Anomalie ou Normal dans une heure, avec la probabilité | 200, 422, 503 |
| `GET /stations` | Stations reçues par Kafka, et leur dernière mesure | 200, 503 |
| `GET /stations/{location_id}/pm25` | PM2.5 dans une heure, d'après les dernières mesures reçues | 200, 404, 422, 503 |

## Requête
Les deux prévisions reçoivent les mêmes données : **au moins 25 heures qui se suivent, pour une seule station**. L'API calcule elle-même les 11 variables du modèle (valeurs des heures précédentes, moyenne sur 24 h, heure, jour, mois).
```json
{
  "station": "Marrakech",
  "mesures": [
    {"datetime": "2026-12-15T22:00:00Z", "pm1": 10.0, "pm25": 15.0, "relativehumidity": 40.0, "temperature": 18.0}
  ]
}
```
Une seule heure est montrée ici. Exemple complet avec de vraies mesures OpenAQ : `exemples/requete.json`. Exemple refusé : `exemples/requete_invalide.json`.

Réponse de `/predict/pm25` :
```json
{"station": "Marrakech", "derniere_mesure": "2026-12-16T22:00:00Z", "heure_prevue": "2026-12-16T23:00:00Z",
 "model_name": "air_quality_pm25_forecaster", "model_version": 1, "temps_inference_ms": 35.41,
 "pm25_prevu": 34.4, "niveau": "moyen"}
```
`/predict` renvoie à la place `prediction` (`Anomalie` ou `Normal`), `probabilite_anomalie` et `seuil_decision`.

| Règle | Détail |
|---|---|
| Heures | Piles, avec fuseau, une ligne par heure. Converties en UTC, comme dans KAN-25 |
| Valeurs | PM entre 0 et 1000 µg/m³ (règle de KAN-25), humidité entre 0 et 100 %, température entre -50 et 70 °C |
| Valeur absente | `null`. Trois heures de suite au plus sont comblées, comme dans KAN-25 |
| Dernière heure | Toujours complète |
| Champ inconnu | Refusé, pour repérer les fautes de frappe |

## Flux OpenAQ dans Kafka
Le simulateur ne peut pas alimenter ce modèle (voir Limites). On rejoue donc de vraies mesures OpenAQ dans Kafka, en accéléré : 1 seconde pour 1 heure réelle.
```
openaq_maroc.csv -> Kafka (openaq_measurements) -> PostgreSQL (openaq_measurements) -> API -> PostgreSQL (openaq_predictions)
```
À préparer une fois :
- Kafka et PostgreSQL du `docker-compose.yml` principal doivent tourner : `docker compose up -d --wait kafka postgres`, depuis la racine ;
- `mlops/.env` doit contenir les lignes `POSTGRES_*` (voir `mlops/.env.example`), avec le mot de passe du `.env` principal.

Depuis la racine du dépôt :
```
python mlops/flux/flux_openaq.py suivre --vider      (terminal 1, à lancer en premier)
python mlops/flux/flux_openaq.py rejouer             (terminal 2)
python mlops/flux/flux_openaq.py bilan
```
| Commande | Effet |
|---|---|
| `rejouer` | Envoie les mesures dans l'ordre du temps. Options : `--debut 2026-09-24`, `--heures 168`, `--pause 1` |
| `suivre` | Enregistre chaque mesure, puis demande à l'API la prévision de l'heure suivante. `--vider` efface les deux tables `openaq_*` |
| `bilan` | Compare les prévisions aux vraies valeurs et trace `preuves/flux_openaq.png` |

- Les mesures rejouées viennent du **jeu de test** : le modèle ne les a pas vues pendant son entraînement.
- Il faut 25 heures par station avant la première prévision.
- Une prévision enregistrée n'est jamais remplacée : elle a bien été faite avant la vraie valeur.
- Une mesure reçue deux fois n'est enregistrée qu'une fois. La position dans Kafka n'est validée qu'après l'écriture dans PostgreSQL.
- Le topic et les tables sont séparés du pipeline KAN-10 à KAN-16, qui exige NO2 et O3.

Résultat sur une semaine (24 au 30 septembre 2026), avec le champion version 1 : 504 mesures, 429 prévisions comparées, erreur moyenne de 3,71 µg/m³ contre 4,02 pour la référence « comme maintenant ».

## Erreurs
Toutes ont la même forme : `{"erreur": "code", "detail": "explication"}`, avec la liste `problemes` pour les données invalides.

| HTTP | Code | Cause |
|---|---|---|
| 422 | `donnees_invalides` | Champ manquant, mal écrit ou hors limites |
| 422 | `mesures_insuffisantes` | Heures absentes ou en double, trop de valeurs manquantes |
| 404 | `station_inconnue` | Aucune mesure reçue pour cette station |
| 503 | `flux_indisponible` | PostgreSQL ne répond pas, ou le flux n'a jamais été lancé |
| 503 | `aucun_champion` | Aucun modèle validé pour cette tâche |
| 503 | `modele_refuse` | L'alias `champion` désigne une version non validée, ou aux variables incompatibles |
| 503 | `mlflow_indisponible` | MLflow ne répond pas et aucun modèle n'était déjà chargé |
| 503 | `non_charge`, `chargement_impossible` | Démarrage en cours, ou modèle illisible |
| 500 | `erreur_interne` | Erreur imprévue : le détail est dans le journal de l'API |

## Promotion et rollback
Le modèle est chargé une fois, puis gardé en mémoire. Toutes les 30 secondes (`API_VERIFICATION_S`), l'API relit seulement l'alias `champion` et recharge le modèle si la version a changé. Pour ne pas attendre :
```
python ml/registry.py rollback --tache regression --raison "..."
curl.exe -X POST http://localhost:8000/model/reload
```
Si MLflow s'arrête, le champion déjà chargé continue de servir et `/model` affiche `mlflow_indisponible`. Si l'API démarre sans MLflow, elle répond 503 puis se rétablit seule.

## Fichiers
| Fichier | Rôle |
|---|---|
| `main.py` | Adresses, erreurs, journal |
| `gestion.py` | Connexion au registre, contrôle et rechargement des modèles |
| `preparation.py` | Calcul des variables, identique à `ml/prepare_data.py` |
| `schemas.py` | Format des requêtes et des réponses (Pydantic) |
| `mesures.py` | Lecture du flux OpenAQ dans PostgreSQL |
| `mesurer_latence.py` | Temps de réponse de l'API en marche |
| `test_api.py` | 36 tests, sans Docker ni téléchargement |
| `Dockerfile`, `requirements.txt` | Image Python 3.11, mêmes versions que l'entraînement |
| `../flux/flux_openaq.py`, `../flux/tables.sql` | Flux OpenAQ : Kafka, PostgreSQL et bilan |
| `../flux/test_flux.py` | 5 tests du flux |

L'image reprend `ml/registry.py` et `ml/evaluate.py` : l'API charge et utilise le modèle exactement comme KAN-27 et KAN-28. `.env` et les données n'entrent pas dans l'image.

## Tests et latence
```
pip install -r mlops/api/requirements-test.txt
python -m pytest mlops/api/test_api.py mlops/flux/test_flux.py -v
python mlops/api/mesurer_latence.py
```
Latence mesurée avec l'API dans Docker, sur un PC du groupe (200 requêtes, une à la fois) :

| Durée | Médiane | p95 | Maximum |
|---|---|---|---|
| Réponse complète | 45,0 ms | 78,6 ms | 111,2 ms |
| Modèle seul | 15,5 ms | 32,3 ms | 47,6 ms |

Les tests couvrent : variables identiques à celles de `prepare_data.py`, données valides et invalides, absence de champion, modèle refusé, panne de MLflow, promotion et rollback.

## Pour Airflow et le dashboard
- Vérifier avant d'appeler : `GET /ready?tache=regression`.
- Après une promotion dans un DAG : `POST /model/reload`.
- Dans le réseau de `mlops/docker-compose.yml`, l'adresse est `http://api:8000`.
- **À régler avec Boubker** : ce réseau s'appelle `air-quality-network`, mais celui du `docker-compose.yml` principal prend le préfixe du projet (`ta13-air-quality_air-quality-network`). Ce sont deux réseaux séparés : Airflow ne voit donc ni `http://mlflow:5000` ni `http://api:8000`. Ajouter `name: air-quality-network` au réseau du fichier principal les réunit.

## Limites
- **Données du simulateur (Kafka, PostgreSQL)** : elles ne peuvent pas alimenter ce modèle. Il manque PM1, et chaque mesure est tirée au hasard, sans lien avec la précédente. L'API attend de vraies mesures horaires, comme celles d'OpenAQ.
- **Flux OpenAQ** : ce sont de vraies mesures, mais du passé. C'est un flux rejoué, pas du direct.
- Le modèle suit bien les variations lentes, mais voit les pics soudains avec une heure de retard.
- Le modèle a appris sur trois stations (Marrakech, Benguérir, Melilla). Ailleurs, ses prévisions ne sont pas vérifiées.
- Les pics sont difficiles à prévoir : sur le jeu de test, l'erreur moyenne est d'environ 4,8 µg/m³ (KAN-27).
- `probabilite_anomalie` est un score du modèle, pas une fréquence réelle : la comparer au seuil.
- L'API n'a pas d'authentification. Elle n'est ouverte que sur `localhost`.
