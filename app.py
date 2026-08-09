import logging
import os
import re

from flask import Flask, jsonify, render_template, request

import lakebase
from weather_client import WeatherClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("weather-intelligence")

app = Flask(__name__)
weather_client = WeatherClient()

SCHEMA = os.getenv("WEATHER_SCHEMA", "weather")
DOCS = os.getenv("WEATHER_DOCUMENTS_TABLE", "weather_documents")
EMBEDS = os.getenv("WEATHER_EMBEDDINGS_TABLE", "weather_embeddings")
MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

_model = None


def ident(name):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Invalid SQL identifier: {name}")
    return '"' + name.replace('"', '""') + '"'


def ensure_tables():
    """Create the weather schema/tables/index if they do not already exist."""
    s, d, e = map(ident, (SCHEMA, DOCS, EMBEDS))

    lakebase.run_write(f"CREATE SCHEMA IF NOT EXISTS {s}")

    lakebase.run_write(
        f"""
        CREATE TABLE IF NOT EXISTS {s}.{d} (
            id TEXT PRIMARY KEY,
            location TEXT NOT NULL,
            source_type TEXT NOT NULL
                CHECK (source_type IN ('alert', 'forecast')),
            headline TEXT,
            narrative_text TEXT NOT NULL,
            issued_at TIMESTAMPTZ,
            effective_at TIMESTAMPTZ,
            payload JSONB NOT NULL,
            synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )

    lakebase.run_write(
        f"CREATE INDEX IF NOT EXISTS idx_{DOCS}_location "
        f"ON {s}.{d}(location)"
    )
    lakebase.run_write(
        f"CREATE INDEX IF NOT EXISTS idx_{DOCS}_source_type "
        f"ON {s}.{d}(source_type)"
    )

    lakebase.run_write(
        f"""
        CREATE TABLE IF NOT EXISTS {s}.{e} (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL
                REFERENCES {s}.{d}(id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            chunk_text TEXT NOT NULL,
            embedding VECTOR(384) NOT NULL,
            model_name TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE(document_id, chunk_index)
        )
        """
    )

    # Lakebase's vector extension provides this ANN index method.
    lakebase.run_write(
        f"""
        CREATE INDEX IF NOT EXISTS idx_{EMBEDS}_vector
        ON {s}.{e} USING lakebase_ann
        (embedding vector_cosine_ops)
        """
    )


def embedding_model():
    """Load the embedding model once per App process."""
    global _model

    if _model is None:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model %s on CPU", MODEL_NAME)
        _model = SentenceTransformer(MODEL_NAME, device="cpu")

    return _model


@app.errorhandler(Exception)
def errors(err):
    logger.exception("Unhandled application error")
    return jsonify({"error": str(err)}), 500


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok"})


@app.route("/weather/sync", methods=["POST"])
def sync():
    body = request.get_json(silent=True) or {}

    locations = body.get("locations")
    limit = body.get("limit", 50)

    if not isinstance(locations, list) or not locations:
        return jsonify(
            {"error": "locations must be a non-empty JSON array"}
        ), 400

    if len(locations) > 20:
        return jsonify({"error": "maximum 20 locations per request"}), 400

    try:
        limit = max(1, min(int(limit), 200))
    except (TypeError, ValueError):
        return jsonify({"error": "limit must be an integer"}), 400

    locations = [
        x.strip()
        for x in locations
        if isinstance(x, str) and x.strip()
    ]

    if not locations:
        return jsonify(
            {"error": "locations must contain non-empty strings"}
        ), 400

    ensure_tables()

    docs = weather_client.fetch_documents(locations, limit=limit)
    count = lakebase.upsert_weather_documents(docs, SCHEMA, DOCS)

    return jsonify(
        {
            "status": "ok",
            "locations": locations,
            "documents_fetched": len(docs),
            "documents_upserted": count,
            "table": f"{SCHEMA}.{DOCS}",
        }
    )


@app.route("/weather/search", methods=["POST"])
def search():
    body = request.get_json(silent=True) or {}

    query = body.get("query")
    top_k = body.get("top_k", 5)

    if not isinstance(query, str) or not query.strip():
        return jsonify(
            {"error": "query must be a non-empty string"}
        ), 400

    try:
        top_k = max(1, min(int(top_k), 20))
    except (TypeError, ValueError):
        return jsonify({"error": "top_k must be an integer"}), 400

    ensure_tables()

    embedding_count = lakebase.scalar(
        f'SELECT COUNT(*) FROM "{SCHEMA}"."{EMBEDS}"'
    )

    if not embedding_count:
        return jsonify(
            {
                "query": query.strip(),
                "results": [],
                "message": (
                    "No embeddings yet. Run /weather/sync, "
                    "then ingest_weather_embeddings.py."
                ),
            }
        )

    model = embedding_model()

    vector = model.encode(
        query.strip(),
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()

    results = lakebase.semantic_search(
        vector,
        top_k,
        SCHEMA,
        DOCS,
        EMBEDS,
    )

    return jsonify(
        {
            "query": query.strip(),
            "top_k": top_k,
            "results": results,
        }
    )


if __name__ == "__main__":
    app.run(
        host=os.getenv("FLASK_RUN_HOST", "0.0.0.0"),
        port=int(os.getenv("FLASK_RUN_PORT", os.getenv("PORT", "8000"))),
    )
