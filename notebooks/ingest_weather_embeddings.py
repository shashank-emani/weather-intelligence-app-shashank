# Databricks notebook source
# MAGIC %pip install -q "sentence-transformers>=5.0,<6" "psycopg2-binary>=2.9.9,<3" "databricks-sdk>=0.89.0,<1"

# COMMAND ----------
import sys
from pathlib import Path
repo_root=Path.cwd()
if str(repo_root) not in sys.path: sys.path.insert(0,str(repo_root))
from ingest_weather_embeddings import main
main()
