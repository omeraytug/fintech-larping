"""Start the MLflow server with PostgreSQL as its backend store.

Creates the `mlflow` database on first start. Postgres init scripts only run
on an empty data volume, so they would never fire for an existing `pgdata`;
creating it here works for fresh and existing volumes alike. MLflow then
creates and migrates its own tables in that database.

The backend URI (which contains the password) is passed through the
environment rather than the command line.
"""

import os
from urllib.parse import quote

import psycopg
from psycopg import sql

user = os.environ["POSTGRES_USER"]
password = os.environ.get("POSTGRES_PASSWORD", "")
host = os.environ.get("POSTGRES_HOST", "postgres")
port = os.environ.get("POSTGRES_PORT", "5432")
database = os.environ.get("MLFLOW_DATABASE", "mlflow")

# CREATE DATABASE cannot run inside a transaction, hence autocommit.
with psycopg.connect(
    host=host,
    port=port,
    user=user,
    password=password or None,
    dbname=os.environ["POSTGRES_DB"],
    autocommit=True,
) as conn:
    exists = conn.execute(
        "SELECT 1 FROM pg_database WHERE datname = %s", (database,)
    ).fetchone()
    if exists is None:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
        print(f"Created database {database!r}", flush=True)

credentials = quote(user, safe="") + (
    f":{quote(password, safe='')}" if password else ""
)
os.environ["MLFLOW_BACKEND_STORE_URI"] = (
    f"postgresql://{credentials}@{host}:{port}/{database}"
)
os.execvp(
    "mlflow",
    [
        "mlflow",
        "server",
        "--host",
        "0.0.0.0",
        "--port",
        "5000",
        # Clients upload artifacts through the server (no shared filesystem).
        "--artifacts-destination",
        "/mlflow/artifacts",
    ],
)
