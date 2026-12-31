# Airflow (image de l'equipe) + un environnement Python separe pour les scripts de ml/.
# Separe, car Airflow 2.10 impose des versions de bibliotheques trop anciennes pour MLflow 3 et nos modeles.
FROM apache/airflow:2.10.4-python3.11
USER root
RUN mkdir /opt/ml && chown airflow: /opt/ml
USER airflow
COPY mlops/api/requirements.txt /opt/ml/requirements.txt
RUN python -m venv /opt/ml/venv && /opt/ml/venv/bin/pip install --no-cache-dir -r /opt/ml/requirements.txt
