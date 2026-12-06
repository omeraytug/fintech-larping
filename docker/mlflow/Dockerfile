# MLflow tracking server backed by PostgreSQL.
#
# The official image is only `pip install mlflow`; talking to PostgreSQL
# needs a driver on top. Its SQLAlchemy (2.1) maps `postgresql://` to
# psycopg 3, the same driver the project uses. Versions are pinned so the
# server and the `mlflow-skinny` client in pyproject.toml stay in step.
FROM ghcr.io/mlflow/mlflow:v3.18.0

RUN pip install --no-cache-dir "psycopg[binary]==3.3.9"

COPY start.py /usr/local/bin/mlflow-start.py

EXPOSE 5000
ENTRYPOINT ["python", "/usr/local/bin/mlflow-start.py"]
