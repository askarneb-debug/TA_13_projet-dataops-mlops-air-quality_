# Se construit depuis la racine du depot : l'API reutilise le code de ml/ (voir mlops/docker-compose.yml)
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/matplotlib GIT_PYTHON_REFRESH=quiet

COPY mlops/api/requirements.txt mlops/api/requirements.txt
RUN pip install --no-cache-dir -r mlops/api/requirements.txt

COPY ml/*.py ml/
COPY mlops/api/*.py mlops/api/
COPY mlops/api/exemples mlops/api/exemples

RUN useradd --create-home api
USER api
EXPOSE 8000
CMD ["uvicorn", "main:app", "--app-dir", "mlops/api", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
