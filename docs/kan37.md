# KAN-37 • Recette d’intégration du 31 décembre 2026

**Conclusion provisoire.** La chaîne de données fonctionne par lot sur le portable. Trois des six contrôles de services et de cohérence ont réussi. La validation du flux continu, des DAG et du modèle servi reste ouverte. Le rapport distingue les essais sur services actifs des tests avec doublures.

Base de travail `5e87b6f` de `main`, branche `feature/boubker-infrastructure`. Environnement Windows, Python 3.11.9, Java 17, PySpark 3.5.8, PostgreSQL 17.12, Kafka local à un broker.

## Résultats observés

La commande `python -m pytest -q tests mlops/flux/test_flux.py` a terminé avec **54 tests réussis** en 20,39 secondes et un code de sortie 0. Sous Windows, un message d’authentification est apparu en fin de processus Spark après le bilan. Sa cause reste à isoler. Les tests d’entraînement, du registre et de l’API MLflow sont hors de ce décompte.

| Contrôle | Résultat vérifié | Limite |
| --- | --- | --- |
| Kafka | Les trois topics sont disponibles. Les 30 publications simulées de trois capteurs ont été acquittées et relues. | Lot de test, hors OpenAQ. |
| ETL | Spark a lu 30 messages, produit 30 mesures et 5 anomalies. Les 5 anomalies font partie des 30 mesures. Aucun rejet ni doublon. | Lecture et écriture Kafka natives par lot. Le checkpoint Structured Streaming n’a pas démarré sous Windows. |
| PostgreSQL | Deux écritures des mêmes identifiants laissent 30 mesures et 5 anomalies. Le rapprochement vérifie les identifiants et le contenu des lignes. | Les tables OpenAQ ont été créées sans chargement. |
| Catalogue | 2 jeux de données, 27 colonnes, 8 relations. Aucune valeur manquante sur ce lot. La deuxième insertion des relations n’en ajoute aucune. | Collecteur appelé directement, hors ordonnanceur. |
| Tableau de bord | Les requêtes réelles affichent 30 mesures, 100 % de complétude sur les quatre polluants et 0 doublon. | Calcul vérifié avec interface simulée. Aucune recette visuelle Streamlit. |
| Airflow | Compose interprète la base et sa surcharge ML. Les tests vérifient les montages et les alertes avec transports simulés. | Service indisponible sur le port 8080. Aucun message envoyé. |
| MLflow et API | La configuration Compose MLOps est interprétable. Les tests du contrôle de version utilisent des réponses simulées. | Ports 5000 et 8000 indisponibles. Aucun champion réel ni prédiction validés. |

Les trois contrôles positifs de `scripts.validate_kan37` concernent Kafka, le rapprochement ETL et le catalogue. Le détail ci-dessus développe aussi les sous-étapes. Ce score ne mesure pas le pourcentage d’achèvement du projet.

## Refaire les vérifications

Depuis la racine du dépôt, employer un environnement Python 3.11 dédié avec Java 17 et Docker Compose. Configurer les valeurs locales de `.env.example` dans un fichier privé. Pour une base déjà utilisée, conserver les identifiants existants. Ne jamais versionner le fichier. Laisser les destinations d’alerte vides pendant la recette.

```powershell
python -m pip install -r requirements-kan37.txt
$env:PYSPARK_PYTHON = (Get-Command python).Source
$env:SPARK_LOCAL_IP = "127.0.0.1"
python -m pytest -q tests mlops/flux/test_flux.py
python -m dataops.iot.topics --check-only
python -m scripts.validate_kan37
```

Le contrôleur accepte `--env-file chemin`. Il lit les données et vérifie la prédiction PM2.5 sur l’exemple fourni si le service est prêt. Il ne promeut aucun modèle et ne déclenche aucun DAG. Un seul échec entraîne un code de sortie non nul. La comparaison ETL attend le même périmètre dans Kafka et PostgreSQL. Utiliser un lot de recette isolé, sans producteur actif ni historique expiré en base.

### Recalculer le lot avec Spark

```powershell
python -m scripts.kan37_batch
```

Par défaut, ce calcul ne publie rien. Si le résolveur Maven est inaccessible, préciser `--jars chemin` avec les quatre fichiers contrôlés de Maven Central dans ce répertoire. Les versions sont celles du connecteur Spark 3.5.8 pour Scala 2.12.

- `org.apache.spark` fournit `spark-sql-kafka-0-10_2.12` et `spark-token-provider-kafka-0-10_2.12` en version 3.5.8.
- `org.apache.kafka` fournit `kafka-clients` 3.4.1.
- `org.apache.commons` fournit `commons-pool2` 2.11.1.

Sous Windows, un chemin temporaire contenant un point d’exclamation peut interrompre le lanceur Spark. Affecter à `TEMP` et `TMP` un dossier temporaire local sans ce caractère pour la session. Pour les checkpoints, suivre la procédure Linux de [la documentation streaming](streaming.md).

Pour **un nouveau lot uniquement**, employer une base et des topics de recette vides. Les nouveaux volumes initialisent les schémas ETL, OpenAQ et catalogue sans jeu factice. Sur un volume existant, vérifier les schémas puis appliquer les scripts SQL idempotents manquants, sans réinitialiser le volume. Les sources sont [01_etl.sql](../infrastructure/postgres/init/01_etl.sql), [tables.sql](../mlops/flux/tables.sql) et [03_catalog.sql](../infrastructure/postgres/init/03_catalog.sql).

```powershell
python -m dataops.iot.producer --count 30 --interval 0.05 --seed 37 --anomaly-rate 0.25 --verify
python -m scripts.kan37_batch --publish
python -m dataops.catalog.metadata_collector
python -c "from dataops.catalog.metadata_collector import build_engine; from dataops.catalog.lineage_builder import upsert_lineage; print(upsert_lineage(build_engine()))"
python -m scripts.validate_kan37
```

L’option `--publish` exige des sorties vides, écrit le lot et rejoue le stockage PostgreSQL. Ne pas la lancer en concurrence avec le flux continu. Si une publication s’interrompt, inspecter les offsets avant toute reprise.

## Conditions de clôture

1. Exécuter le flux Structured Streaming avec checkpoint, puis le redémarrer et vérifier les offsets et les doublons.
2. Vérifier la disponibilité du réseau MLOps avant de charger [la surcharge Airflow](../mlops/airflow/docker-compose.airflow-ml.yml). Contrôler la métabase, le scheduler, les cinq DAG et les erreurs d’import. Conserver les identifiants des exécutions du catalogue et du traitement quotidien.
3. Rétablir les jeux OpenAQ de référence et vérifier le modèle PM2.5 dans le registre. Comparer sa version avec la réponse de l’API et contrôler une prédiction réelle. Distinguer la régression de la classification, qui peut légitimement rester sans champion.
4. Vérifier les écrans avec les services réels, conserver les résultats horodatés, obtenir la revue de l’équipe et actualiser Jira. Ne pas clôturer KAN-37 sur les seuls tests locaux.
