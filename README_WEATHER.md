# Weather Intelligence — Unstructured Data → Lakebase Vector Search → REST API

## Pipeline

NWS API → `weather_documents` → chunking → `sentence-transformers/all-MiniLM-L6-v2` → `weather_embeddings` → pgvector cosine search → Flask REST API.

The National Weather Service API is free and does not require an API key. The client sends a descriptive User-Agent.

## Lakebase

This project reuses the existing Lakebase Autoscaling database:

`Support Ticket System → production → databricks_postgres`

The application uses a dedicated `weather` schema:

- `weather.weather_documents`
- `weather.weather_embeddings`

The embedding column is `VECTOR(384)` and the embeddings use the same
`all-MiniLM-L6-v2` model for both ingestion and retrieval.

## Databricks App setup

Attach the existing Lakebase database to the Databricks App:

- Project: Support Ticket System
- Branch: production
- Database: databricks_postgres
- Resource key: `postgres`
- Grant the resource permission required by the App to connect/create

The App receives its Lakebase connection variables from the attached resource.

`app.yaml` maps:

```yaml
- name: ENDPOINT_NAME
  valueFrom: "postgres"
```

Do not put a PostgreSQL password, OAuth token, client secret, or secret URL in Git.

## Vector prerequisite

Lakebase Search/vector support must be enabled for the project.

Run the required extension setup once if it has not already been done:

```sql
CREATE EXTENSION IF NOT EXISTS lakebase_vector CASCADE;
```

Verify:

```sql
SELECT extname, extversion
FROM pg_extension
WHERE extname IN ('lakebase_vector', 'vector');
```

The `weather_embeddings.embedding` column is `VECTOR(384)`.

## Run the pipeline

### 1. Deploy the App

Deploy the existing Databricks App from the workspace/Git source.

### 2. Harvest weather documents

Call:

```http
POST /weather/sync
```

Body:

```json
{
  "locations": ["Chicago, IL", "Austin, TX"],
  "limit": 50
}
```

The endpoint fetches active alerts and narrative forecasts from the NWS API and upserts them into `weather.weather_documents`.

### 3. Verify documents

```sql
SELECT *
FROM weather.weather_documents
LIMIT 20;
```

### 4. Generate embeddings

For Free Edition, use:

`notebooks/ingest_weather_embeddings.py`

The notebook uses:

- Serverless Python compute
- Databricks `WorkspaceClient`
- a short-lived Lakebase database credential
- `psycopg`
- `sentence-transformers/all-MiniLM-L6-v2`
- CPU inference
- 800-character chunks
- 100-character overlap
- small batches to limit memory use

Do not print or save the generated database credential.

### 5. Verify embeddings

```sql
SELECT
    COUNT(*) AS total_embeddings,
    COUNT(DISTINCT document_id) AS documents
FROM weather.weather_embeddings;
```

Verify the dimension:

```sql
SELECT
    vector_dims(embedding) AS dimensions,
    COUNT(*) AS count
FROM weather.weather_embeddings
GROUP BY vector_dims(embedding);
```

Expected dimension: `384`.

### 6. Semantic search

Call:

```http
POST /weather/search
```

Body:

```json
{
  "query": "flash flood risk this weekend",
  "top_k": 5
}
```

The endpoint embeds the query with the same MiniLM model and performs cosine-distance retrieval using pgvector's `<=>` operator.

Example response shape:

```json
{
  "query": "flash flood risk this weekend",
  "top_k": 5,
  "results": [
    {
      "document_id": "...",
      "location": "Chicago, IL",
      "headline": "...",
      "narrative_text": "...",
      "chunk_text": "...",
      "similarity": 0.82
    }
  ]
}
```

## REST endpoints

### Health

```http
GET /healthz
```

### Sync

```http
POST /weather/sync
```

### Search

```http
POST /weather/search
```

`top_k` is clamped to 1–20 and an empty query returns a validation error.

## Schema

### `weather.weather_documents`

| Column | Purpose |
|---|---|
| `id` | Stable document/deduplication key |
| `location` | City/state |
| `source_type` | `alert` or `forecast` |
| `headline` | Alert headline or forecast period |
| `narrative_text` | Unstructured text used for embedding |
| `issued_at` | Source issue time |
| `effective_at` | Effective/start time |
| `payload` | Raw NWS JSON for provenance |
| `synced_at` | Ingestion timestamp |

### `weather.weather_embeddings`

| Column | Purpose |
|---|---|
| `id` | Stable embedding-row ID |
| `document_id` | Foreign key to `weather_documents.id` |
| `chunk_index` | Chunk position |
| `chunk_text` | Text represented by the vector |
| `embedding` | `VECTOR(384)` |
| `model_name` | Embedding model |
| `created_at` | Embedding timestamp |

## Design decisions

The NWS API was chosen because it is public, free, requires no API key, and provides useful narrative weather text such as alert descriptions, instructions, and detailed forecasts.

The pipeline uses `all-MiniLM-L6-v2` because it produces 384-dimensional embeddings and is lightweight enough for CPU inference in a Free Edition environment.

Text is normalized and split using an 800-character chunk size with 100-character overlap. The overlap preserves context around chunk boundaries.

Writes use PostgreSQL/`psycopg2`-style SQL with explicit `::vector` casting rather than Spark JDBC.

## Known limitations

- The demo uses a curated US city/state coordinate map in `weather_client.py`.
- NWS data is time-sensitive; active alerts can expire.
- The sample implementation is intended for a boot-camp assignment rather than production-scale ingestion.
- The embedding model is loaded once per App process and runs on CPU in the Free Edition setup.
