# Databricks notebook source
# MAGIC %pip install -q "sentence-transformers>=5.0,<6" "psycopg2-binary>=2.9.9,<3" "databricks-sdk>=0.89.0,<1"
# MAGIC
# MAGIC # If Databricks asks to restart Python after installing packages, restart the Python
# MAGIC # session, then run the next cell.

# COMMAND ----------

import sys
from pathlib import Path

# Add the Git repository root to Python's import path.
repo_root = Path.cwd()
for candidate in [repo_root, *repo_root.parents]:
    if (candidate / "lakebase.py").exists() and (candidate / "ingest_weather_embeddings.py").exists():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break

from ingest_weather_embeddings import main

main()
