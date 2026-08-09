"""
Lakebase weather embedding ingestion.

The Databricks App uses lakebase.py for its resource-injected connection.
This script contains the required psycopg2-based embedding/write logic and
can also be imported by a Databricks notebook after a connection is supplied.

For the Free Edition notebook workflow, use notebooks/ingest_weather_embeddings.py
and its notebook connection cell, then call run_with_connection(conn).
"""

import hashlib
import logging
import os
from datetime import datetime, timezone

from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("weather-embeddings")

SCHEMA = os.getenv("WEATHER_SCHEMA", "weather")
DOCS = os.getenv("WEATHER_DOCUMENTS_TABLE", "weather_documents")
EMBEDS = os.getenv("WEATHER_EMBEDDINGS_TABLE", "weather_embeddings")
MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


def chunks(text):
    text = " ".join((text or "").split())

    if not text:
        return []

    if CHUNK_SIZE <= CHUNK_OVERLAP:
        raise ValueError(
            "CHUNK_SIZE must be greater than CHUNK_OVERLAP"
        )

    output = []
    start = 0

    while start < len(text):
        end = min(len(text), start + CHUNK_SIZE)
        output.append(text[start:end])

        if end >= len(text):
            break

        start = end - CHUNK_OVERLAP

    return output


def run_with_connection(conn, batch_size=5):
    """
    Read documents and write embeddings using an existing psycopg2/psycopg
    connection. Processing in small batches keeps memory usage low.
    """
    model = SentenceTransformer(MODEL, device="cpu")

    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT id, narrative_text
            FROM "{SCHEMA}"."{DOCS}"
            ORDER BY synced_at
            """
        )
        documents = cur.fetchall()

    total = 0

    for start in range(0, len(documents), batch_size):
        batch = documents[start:start + batch_size]
        rows = []

        for document_id, narrative_text in batch:
            parts = chunks(narrative_text)

            if not parts:
                continue

            vectors = model.encode(
                parts,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=4,
            )

            for chunk_index, (chunk_text, vector) in enumerate(
                zip(parts, vectors)
            ):
                embedding_id = hashlib.sha256(
                    f"{document_id}:{chunk_index}".encode()
                ).hexdigest()

                rows.append(
                    (
                        embedding_id,
                        document_id,
                        chunk_index,
                        chunk_text,
                        "[" + ",".join(
                            str(float(x)) for x in vector
                        ) + "]",
                        MODEL,
                        datetime.now(timezone.utc),
                    )
                )

        if not rows:
            continue

        with conn.cursor() as cur:
            for row in rows:
                cur.execute(
                    f"""
                    INSERT INTO "{SCHEMA}"."{EMBEDS}"
                    (
                        id,
                        document_id,
                        chunk_index,
                        chunk_text,
                        embedding,
                        model_name,
                        created_at
                    )
                    VALUES (
                        %s,%s,%s,%s,%s::vector,%s,%s
                    )
                    ON CONFLICT(document_id, chunk_index)
                    DO UPDATE SET
                        chunk_text=EXCLUDED.chunk_text,
                        embedding=EXCLUDED.embedding,
                        model_name=EXCLUDED.model_name,
                        created_at=EXCLUDED.created_at
                    """,
                    row,
                )

        conn.commit()
        total += len(rows)

        log.info(
            "Processed documents %d-%d; embeddings written: %d",
            start + 1,
            min(start + batch_size, len(documents)),
            total,
        )

    return total


def main():
    """
    App-runtime entry point.

    The Databricks App has the Lakebase resource environment variables,
    so its existing lakebase.get_connection() helper can be used.
    """
    import lakebase

    with lakebase.get_connection() as conn:
        total = run_with_connection(conn)

    log.info("Upserted %d weather embedding rows", total)


if __name__ == "__main__":
    main()
