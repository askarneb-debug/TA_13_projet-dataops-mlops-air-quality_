# KAN-27 - Évaluation et comparaison des modèles

## En bref
| Tâche | Modèle choisi sur la validation | Résultat sur le test | Décision |
|---|---|---|---|
| Classification H+1 (OpenAQ) | Random Forest | Meilleur que la référence, mais gain de PR-AUC de 0,029 au lieu de 0,05 exigé | **Refusé**, pas de promotion |
| Régression H+1 (OpenAQ) | Random Forest | MAE 4,81 contre 5,03 pour la référence, R² 0,651 | **Accepté**, candidat pour KAN-28 |
| Contrôle technique (PostgreSQL) | Régression logistique | F1 = 1, égal à la règle de KAN-13 | Chaîne validée, jamais de promotion |

## Utilisation
```
python -m pytest ml/test_evaluate.py -v
python ml/evaluate.py
```
MLflow doit tourner sur http://localhost:5000 et contenir les modèles de KAN-26. Options : `--tache classification|regression|pipeline|tout`, `--donnees`, `--config`.

| Fichier | Rôle |
|---|---|
| `ml/evaluate.py` | Vérifie, compare, choisit, évalue sur le test, enregistre dans MLflow |
| `ml/config_kan27.json` | Conditions minimales d'acceptation |
| `ml/test_evaluate.py` | 16 tests fonctionnels, sans Docker ni téléchargement |
| `ml/evaluation/` | Tableaux et graphiques produits (non versionnés, aussi dans MLflow) |

## Méthode
1. **Récupération** : dernier run terminé de chaque modèle de KAN-26, avec ses paramètres, ses métriques et son modèle.
2. **Comparabilité** : même cible, même graine, mêmes données (empreintes SHA-256). Les scores de validation sont recalculés et doivent retrouver ceux de KAN-26. Sinon, le script s'arrête.
3. **Fuite de données** : train, validation et test se suivent dans le temps sans chevauchement, et les modèles n'utilisent que les variables prévues.
4. **Choix sur la validation** : parmi les modèles qui remplissent les conditions, la meilleure PR-AUC (classification) ou la plus petite MAE (régression). À égalité, le plus simple.
5. **Test** : seuls le modèle choisi et la référence y sont évalués. Le seuil de décision reste celui de la validation. Si aucun modèle n'est retenu, le test n'est pas lu.

**Pourquoi la PR-AUC ?** Les anomalies sont rares (2,5 % de la validation). Répondre toujours « normal » donnerait 97,5 % d'exactitude sans rien détecter. La PR-AUC mesure la capacité à repérer les heures à risque, quel que soit le seuil.

## Conditions minimales d'acceptation
Fixées avant d'ouvrir le jeu de test, exigées sur la validation puis sur le test.

| Condition | Limite | Raison |
|---|---|---|
| Gain de PR-AUC sur la référence | ≥ 0,05 | Un modèle doit apporter un progrès net par rapport à une règle gratuite |
| Gain de F1 sur la référence | ≥ 0 | Ne pas faire moins bien une fois le seuil appliqué |
| Rappel des anomalies | ≥ 0,5 | Détecter au moins une anomalie sur deux |
| MAE (régression) | ≤ référence | Idem, pour la concentration |
| R² (régression) | ≥ 0,5 | Expliquer au moins la moitié des variations |
| Latence p95 | ≤ 100 ms | Réponse rapide de l'API (KAN-29) |

Ces limites sont un choix de projet, pas une norme. Les changer après avoir vu le test demanderait une nouvelle évaluation sur des données nouvelles.

## Résultats : classification H+1
**Validation** (6 316 lignes, 155 anomalies)

| Modèle | Exactitude | Précision | Rappel | F1 | PR-AUC | Conditions |
|---|---|---|---|---|---|---|
| Persistance (référence) | 0,977 | 0,538 | 0,542 | 0,540 | 0,423 | |
| Régression logistique | 0,979 | 0,594 | 0,510 | 0,549 | 0,419 | non (PR-AUC) |
| **Random Forest** | 0,980 | 0,600 | 0,503 | 0,547 | **0,549** | oui |
| XGBoost | 0,981 | 0,652 | 0,471 | 0,547 | 0,534 | non (rappel) |

Les scores de XGBoost changent légèrement d'une machine à l'autre. Dans tous nos essais, Random Forest garde la meilleure PR-AUC.

**Test** (6 329 lignes, 789 anomalies)

| Modèle | Exactitude | Précision | Rappel | F1 | PR-AUC | Faux positifs | Faux négatifs |
|---|---|---|---|---|---|---|---|
| Persistance (référence) | 0,929 | 0,716 | 0,716 | 0,716 | 0,738 | 224 | 224 |
| **Random Forest** | 0,931 | 0,702 | 0,772 | 0,735 | 0,767 | 259 | 180 |

- Le gain de PR-AUC est de 0,029 (intervalle à 95 % : 0,005 à 0,056). Il est réel mais inférieur à 0,05 : **le modèle est refusé**.
- Par classe : la classe normale est bien reconnue (F1 0,960), l'anomalie moins (F1 0,735). L'exactitude globale cache cet écart.
- **Faux négatifs** : 180 anomalies ratées, 44 de moins que la référence. 48 % sont à moins de 5 µg/m³ du seuil.
- **Faux positifs** : 259 fausses alertes, 35 de plus que la référence. 52 % sont à moins de 5 µg/m³ du seuil.
- **Débuts d'épisode** (air normal maintenant, anomalie dans une heure) : c'est le cas le plus utile à prévoir. La référence les rate tous, Random Forest en prévoit 46 sur 224 (21 %). Presque toutes les autres bonnes réponses sont des épisodes déjà en cours.

## Résultats : régression H+1
| Jeu | Modèle | MAE (µg/m³) | RMSE | R² |
|---|---|---|---|---|
| Validation | Persistance (référence) | 2,667 | 4,876 | 0,685 |
| Validation | Régression linéaire | 2,788 | 4,602 | 0,719 |
| Validation | **Random Forest** | **2,576** | **4,465** | **0,736** |
| Test | Persistance (référence) | 5,025 | 10,518 | 0,612 |
| Test | **Random Forest** | **4,813** | **9,982** | **0,651** |

La MAE baisse de 0,21 µg/m³ (intervalle à 95 % : 0,13 à 0,29), soit environ 4 %. Le progrès est régulier mais modeste.

## Contrôle technique : données PostgreSQL du pipeline
Tous les modèles et la règle de KAN-13 obtiennent 1,0. L'étiquette vient de seuils sur les variables d'entrée et le simulateur sépare nettement les pics : ce jeu ne peut pas classer les modèles. Il prouve seulement que la chaîne Kafka, Spark, PostgreSQL, MLflow et évaluation fonctionne. `accepte` y vaut toujours `false`.

## Temps
Mesurés sur le PC de développement, avec un seul cœur pour tous, sur 200 prévisions d'une ligne après une mise en route.

| Modèle | Tâche | Entraînement (s) | Prévision : médiane (ms) | Prévision : p95 (ms) |
|---|---|---|---|---|
| Persistance (référence) | classification | 0 | 0,05 | 0,12 |
| Régression logistique | classification | 0,16 | 3,5 | 6,9 |
| XGBoost | classification | 1,8 | 4,0 | 6,7 |
| Random Forest | classification | 4,4 | 46,8 | 68,5 |
| Régression linéaire | régression | 0,05 | 3,9 | 5,0 |
| Random Forest | régression | 12,6 | 56,3 | 81,1 |

Random Forest est le plus lent, car il interroge 200 arbres. Il respecte la limite de 100 ms, mais avec peu de marge : sur un PC chargé, il pourrait la dépasser. À surveiller pour l'API (KAN-29).

## Surapprentissage et limites
- **Random Forest** : ROC-AUC de 0,987 sur le train contre 0,927 sur la validation et 0,952 sur le test. L'écart existe, mais la référence sans apprentissage baisse aussi (0,963, 0,914, 0,943) : il vient en bonne partie de la période.
- **Saisons** : la validation couvre surtout l'été (2,5 % d'anomalies), le test l'automne et le début de l'hiver (12,5 %). Les scores des deux jeux ne se comparent donc pas directement ; il faut comparer chaque modèle à la référence sur le même jeu.
- Les étiquettes viennent d'un seuil : les scores mesurent l'accord avec cette règle, pas la détection d'anomalies réelles vérifiées.
- 3 stations seulement. Le jeu de test OpenAQ a maintenant servi : un modèle modifié à cause de ces résultats devra être évalué sur des données plus récentes. Le script avertit si le test est réutilisé pour un autre modèle.

## Suite : KAN-28 et Airflow (KAN-22)
- `candidat.json` contient tout ce qu'il faut au registre : `accepte`, `model_type`, `run_id`, `model_uri`, `threshold`, métriques et conditions. Seul un modèle avec `accepte = true` peut être promu.
- **Nouveau modèle contre modèle déployé** : `bat_champion()` les compare sur le même jeu. Le nouveau doit gagner au moins 0,01 de PR-AUC sans perdre de F1, ou 0,05 µg/m³ de MAE. Sans modèle déployé, les conditions minimales suffisent. Sinon, l'ancien reste en place.
- `evaluer("classification")` renvoie ce même dictionnaire, avec les clés lues par `MLflowRegistryOperator`. L'opérateur décide aujourd'hui avec F1 ≥ 0,75 seulement : il faudra lui faire lire `accepte`. Pour la régression, `f1_score` est vide.

## Dans MLflow
Expériences `kan27-evaluation-classification`, `kan27-evaluation-regression` et `kan27-evaluation-pipeline`. Le run `comparaison` contient les tableaux, les graphiques et `candidat.json` ; ses runs enfants contiennent les métriques de chaque modèle, sur la validation et sur le test.
