# Databricks notebook source
# MAGIC %pip install -q "sentence-transformers>=5.0,<6" "psycopg[binary]>=3.2,<4" "databricks-sdk>=0.89.0,<1"

# COMMAND ----------

# This notebook uses the notebook's Databricks identity to create a
# short-lived Lakebase credential. Do not store or print the credential.
#
# If you just installed packages, restart Python in a separate cell
# before continuing. Do NOT put code after dbutils.library.restartPython()
# in the same cell.

# COMMAND ----------

from databricks.sdk import WorkspaceClient
import psycopg

w = WorkspaceClient()

ENDPOINT = "projects/support-app/branches/production/endpoints/primary"
HOST = "ep-muddy-dust-d8j16mhb.database.us-east-2.cloud.databricks.com"
DATABASE = "databricks_postgres"
USER = w.current_user.me().user_name

credential = w.postgres.generate_database_credential(
    endpoint=ENDPOINT
)

conn = psycopg.connect(
    host=HOST,
    port=5432,
    dbname=DATABASE,
    user=USER,
    password=credential.token,
    sslmode="require",
)

print("Connected to Lakebase as:", USER)

# COMMAND ----------

# Load the embedding pipeline implementation from the repository.
import sys
from pathlib import Path

repo_root = Path.cwd()

for candidate in [repo_root, *repo_root.parents]:
    if (candidate / "ingest_weather_embeddings.py").exists():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break

from ingest_weather_embeddings import run_with_connection

count = run_with_connection(conn, batch_size=5)

print(f"Embedding ingestion complete: {count} rows written.")

# COMMAND ----------

with conn.cursor() as cur:
    cur.execute("""
        SELECT
            COUNT(*) AS total_embeddings,
            COUNT(DISTINCT document_id) AS documents,
            MIN(model_name) AS model
        FROM weather.weather_embeddings
    """)
    result = cur.fetchone()

print("Total embeddings:", result[0])
print("Documents represented:", result[1])
print("Model:", result[2])

with conn.cursor() as cur:
    cur.execute("""
        SELECT
            vector_dims(embedding) AS dimensions,
            COUNT(*) AS count
        FROM weather.weather_embeddings
        GROUP BY vector_dims(embedding)
        ORDER BY dimensions
    """)

    for row in cur.fetchall():
        print("Dimensions:", row[0], "| Count:", row[1])
