# Weather Intelligence — Unstructured Data → Lakebase Vector Search → REST API

## Pipeline
NWS API → `weather_documents` → chunking → `sentence-transformers/all-MiniLM-L6-v2` → `weather_embeddings` → pgvector cosine search → Flask REST API.

The NWS API is free and requires no API key. The client sends a descriptive User-Agent.

## Lakebase
Reuse the existing Lakebase Autoscaling database:
`Support Ticket System → production → databricks_postgres`

The app creates a dedicated `weather` schema:
- `weather.weather_documents`
- `weather.weather_embeddings`

The embedding column is `VECTOR(384)` with a Lakebase ANN cosine index. Lakebase Search must be enabled for the project, and `lakebase_vector` must be installed.

## Databricks App setup
Create a new App, for example `weather-intelligence-app`. Add the existing Lakebase database as:
- Project: Support Ticket System
- Branch: production
- Database: databricks_postgres
- Permission: Can connect and create
- Resource key: postgres

Databricks injects PGHOST, PGDATABASE, PGPORT, PGSSLMODE and PGUSER.

### ENDPOINT_NAME
In Lakebase → production → Computes → primary → Get ID → Copy resource name. Paste it into `app.yaml`:
`projects/<project-id>/branches/<branch-id>/endpoints/<endpoint-id>`

Do not put a PostgreSQL password or connection URL in Git.

## Vector prerequisite
Before the first sync, enable Lakebase Search for the Lakebase project and run:
`CREATE EXTENSION IF NOT EXISTS lakebase_vector CASCADE;`
Verify that both `lakebase_vector` and `vector` appear in `pg_extension`.

## Run
1. Deploy the App.
2. Call `POST /weather/sync` with `{"locations":["Chicago, IL","Austin, TX"],"limit":50}`.
3. Verify: `SELECT * FROM weather.weather_documents LIMIT 20;`
4. Run `python ingest_weather_embeddings.py`, or the notebook wrapper.
5. Verify: `SELECT * FROM weather.weather_embeddings LIMIT 20;`
6. Search with `POST /weather/search` and `{"query":"flash flood risk this weekend","top_k":5}`.

## Embedding design
Chunk size: 800 characters. Overlap: 100 characters. Model: `sentence-transformers/all-MiniLM-L6-v2`. Dimension: 384. Writes use psycopg2 and `execute_values`; no Spark JDBC.

## Limitations
The demo uses a curated US city/state coordinate map. Add coordinates in `weather_client.py` for additional locations.


## Troubleshooting: `can't adapt type 'dict'`
The NWS raw payload is a Python dictionary. The application wraps it with `psycopg2.extras.Json` before writing to the PostgreSQL `JSONB` column because psycopg2 does not automatically adapt a Python dictionary to JSONB.


## Running the embedding notebook
Open `notebooks/ingest_weather_embeddings.py` as a Databricks notebook. Run the first cell to install `sentence-transformers`, `psycopg2-binary`, and `databricks-sdk`. If the notebook prompts for a Python restart, restart the session and then run the second cell. The second cell imports the repository's `ingest_weather_embeddings.py` and runs `main()`.

The embedding script writes each embedding with the parent `weather_documents.id` as `document_id`.
