# KAN-26 - Entraînement des modèles (qualité de l'air)

## Objectifs
| Tâche | Question posée, une heure à l'avance (H+1) | Expérience MLflow |
|---|---|---|
| Classification (prioritaire) | PM2.5 dépassera-t-il 35,4 µg/m³ (anomalie) ou non (normal) ? | `kan26-classification` |
| Régression (complémentaire) | Quelle sera la concentration de PM2.5 ? | `kan26-regression` |

**Pourquoi prédire à H+1 ?** L'étiquette vient d'un seuil sur PM2.5. Si on la prédisait pour l'heure actuelle, PM2.5 étant aussi une variable d'entrée, le modèle recopierait simplement la règle.

**Pourquoi 35,4 et pas 50 (seuil de KAN-13) ?** C'est la limite de la classe « mauvais » de KAN-25. Avec 50, la validation ne contient que 13 anomalies, trop peu pour choisir un modèle ; avec 35,4 elle en contient environ 155. Le seuil se change dans `config_kan26.json` (`seuil_anomalie_pm25`).

## Utilisation
```
pip install -r ml/requirements.txt
python -m pytest ml/test_train.py -v
python ml/train.py
```
MLflow doit tourner sur http://localhost:5000 (ou définir `MLFLOW_TRACKING_URI`). Options : `--tache classification|regression|tout`, `--donnees`, `--config`.

| Fichier | Rôle |
|---|---|
| `ml/train.py` | Entraînement, choix des hyperparamètres, enregistrement dans MLflow |
| `ml/train_pipeline.py` | Même entraînement sur les données PostgreSQL du pipeline |
| `ml/config_kan26.json` | Graine, seuil d'anomalie et grilles d'hyperparamètres |
| `ml/test_train.py` | 10 tests fonctionnels, sans Docker ni téléchargement |

## Modèles
| Modèle | Tâche | Justification |
|---|---|---|
| Référence « persistance » | les deux | « Dans une heure, ce sera comme maintenant ». Aucun apprentissage : un modèle utile doit faire mieux |
| Régression logistique | classification | Simple et interprétable ; variables normalisées |
| Régression linéaire | régression | Idem |
| Random Forest | les deux | Capte les relations non linéaires, peu de réglages |
| XGBoost | classification | Expérimentation complémentaire ; ignoré si la bibliothèque est absente |

## Méthode
- **Variables** : les 11 variables de KAN-25.
- **Chronologie** : train avant validation, vérifié par le script. `test.csv` n'est jamais lu, il est réservé à KAN-27.
- **Cible exactement à H+1** : les lignes suivies d'un trou de mesure sont écartées, car leur « heure suivante » pouvait être bien plus tard. La dernière ligne de chaque station aussi, car sa cible est dans le jeu suivant.
- **Normalisation** : dans le pipeline scikit-learn, donc apprise sur le train seul.
- **Déséquilibre** (7,7 % d'anomalies dans le train, 2,5 % en validation) : `class_weight` pour la régression logistique et Random Forest, seuil de décision ajusté pour tous, et choix selon la PR-AUC plutôt que l'exactitude (prédire « toujours normal » donnerait déjà 97,5 % d'exactitude).
- **Hyperparamètres** : chaque combinaison de la grille est évaluée sur la validation (PR-AUC en classification, MAE en régression).
- **Reproductibilité** : graine fixe, empreinte SHA-256 des données et commit git enregistrés dans chaque run.

## Résultats sur la validation
| Classification | Précision | Rappel | F1 | PR-AUC |
|---|---|---|---|---|
| Persistance | 0,538 | 0,542 | 0,540 | 0,423 |
| Régression logistique | 0,594 | 0,510 | 0,549 | 0,419 |
| **Random Forest** | 0,600 | 0,503 | 0,547 | **0,549** |
| XGBoost | 0,652 | 0,471 | 0,547 | 0,534 |

| Régression | MAE (µg/m³) | RMSE | R² |
|---|---|---|---|
| Persistance | 2,667 | 4,876 | 0,685 |
| Régression linéaire | 2,788 | 4,602 | 0,719 |
| **Random Forest** | **2,576** | **4,465** | **0,736** |

Random Forest est le meilleur candidat des deux tâches. Il classe nettement mieux les heures à risque (PR-AUC), mais son F1 dépasse à peine la référence : à une heure d'écart, PM2.5 change peu et la persistance est difficile à battre.

## Dans MLflow
Un run par modèle, étiqueté `candidat=oui`, contient les paramètres, les métriques, le modèle et trois fichiers (`validation.png`, `importance_variables.csv`, `essais.csv`). Les runs enfants `-essaiN` gardent chaque combinaison testée. Recharger un modèle : `mlflow.sklearn.load_model("runs:/<run_id>/model")`.

## Données PostgreSQL du pipeline
`python ml/train_pipeline.py` lit `public.air_quality_measurements` (KAN-15), avec la connexion définie dans `.env`. Il enregistre le découpage chronologique 70/15/15 dans `ml/data/pipeline/` et entraîne les mêmes classifieurs dans l'expérience `kan26-pipeline-postgresql`. Tests : `python -m pytest ml/test_train_pipeline.py -v`.

- **Variables** : pm2_5, pm10, no2, o3, temperature, humidity. **Cible** : `is_anomaly`, l'étiquette des règles de KAN-13, pour la mesure en cours.
- **Référence** : la règle PM2.5 ≥ 50 de KAN-13.
- **Un F1 proche de 1 est attendu et n'est pas une preuve de qualité.** Le simulateur sépare nettement les pics (PM2.5 de 80 à 160) des valeurs normales (4 à 20), et l'étiquette vient de seuils sur ces mêmes variables. Ce résultat valide la chaîne technique Kafka, Spark, PostgreSQL, MLflow.
- **Pas de prévision à H+1 ici** : le simulateur tire chaque mesure au hasard, sans lien avec la précédente (`autocorrelation_pm2_5` proche de 0 dans MLflow). Les modèles prédictifs restent donc ceux entraînés sur OpenAQ.

## Intégration Airflow (KAN-22)
`entrainer("classification")` renvoie un dictionnaire JSON avec `model_type`, `threshold`, `f1_score` et `run_id`, les clés lues par `MLflowRegistryOperator`. Attention : `threshold` est ici une probabilité et non une valeur de PM2.5. La tâche `evaluate_model` du DAG devra donc être adaptée, et l'image Airflow devra contenir `ml/requirements.txt`.

## Limites
- Les étiquettes viennent d'un seuil : les scores mesurent l'accord avec cette règle, pas la détection d'anomalies réelles vérifiées.
- Hyperparamètres et seuil de décision sont choisis sur la validation : ses scores sont un peu optimistes. Le test (KAN-27) donnera la mesure juste.
- La validation couvre surtout l'été (mai à septembre 2026), moins pollué que l'hiver.
- 3 stations seulement, sans NO2 ni O3. Les données du pipeline sont simulées et ne permettent pas de prévision.
