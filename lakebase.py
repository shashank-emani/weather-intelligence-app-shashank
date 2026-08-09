import os
from contextlib import contextmanager

import psycopg2
from psycopg2.extras import RealDictCursor, execute_values, Json
from databricks.sdk import WorkspaceClient

_workspace = WorkspaceClient()


def _kwargs():
    missing = [
        x for x in ("PGHOST", "PGDATABASE", "PGUSER")
        if not os.getenv(x)
    ]

    if missing:
        raise RuntimeError(
            "Missing Lakebase resource variables: " + ", ".join(missing)
        )

    endpoint = os.getenv("ENDPOINT_NAME")

    if not endpoint or endpoint.startswith("REPLACE_"):
        raise RuntimeError(
            "Set ENDPOINT_NAME in app.yaml to the primary "
            "Lakebase compute resource name."
        )

    credential = _workspace.postgres.generate_database_credential(
        endpoint=endpoint
    )

    return {
        "host": os.environ["PGHOST"],
        "port": int(os.getenv("PGPORT", "5432")),
        "dbname": os.environ["PGDATABASE"],
        "user": os.environ["PGUSER"],
        "password": credential.token,
        "sslmode": os.getenv("PGSSLMODE", "require"),
        "connect_timeout": 20,
    }


@contextmanager
def get_connection():
    conn = psycopg2.connect(
        **_kwargs(),
        cursor_factory=RealDictCursor,
    )

    try:
        yield conn
    finally:
        conn.close()


def run_query(sql, params=None):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()


def run_write(sql, params=None):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            n = cur.rowcount
        conn.commit()
        return n


def scalar(sql, params=None):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
            return list(row.values())[0] if row else None


def upsert_weather_documents(documents, schema, table):
    if not documents:
        return 0

    sql = f"""
        INSERT INTO "{schema}"."{table}"
        (
            id,
            location,
            source_type,
            headline,
            narrative_text,
            issued_at,
            effective_at,
            payload,
            synced_at
        )
        VALUES %s
        ON CONFLICT(id) DO UPDATE SET
            location=EXCLUDED.location,
            source_type=EXCLUDED.source_type,
            headline=EXCLUDED.headline,
            narrative_text=EXCLUDED.narrative_text,
            issued_at=EXCLUDED.issued_at,
            effective_at=EXCLUDED.effective_at,
            payload=EXCLUDED.payload,
            synced_at=EXCLUDED.synced_at
    """

    values = [
        (
            d["id"],
            d["location"],
            d["source_type"],
            d.get("headline"),
            d["narrative_text"],
            d.get("issued_at"),
            d.get("effective_at"),
            Json(d["payload"]),
            d["synced_at"],
        )
        for d in documents
    ]

    with get_connection() as conn:
        with conn.cursor() as cur:
            execute_values(cur, sql, values, page_size=100)
            n = cur.rowcount
        conn.commit()

    return n


def upsert_embeddings(rows, schema, table):
    if not rows:
        return 0

    sql = f"""
        INSERT INTO "{schema}"."{table}"
        (
            id,
            document_id,
            chunk_index,
            chunk_text,
            embedding,
            model_name,
            created_at
        )
        VALUES %s
        ON CONFLICT(document_id, chunk_index) DO UPDATE SET
            chunk_text=EXCLUDED.chunk_text,
            embedding=EXCLUDED.embedding,
            model_name=EXCLUDED.model_name,
            created_at=EXCLUDED.created_at
    """

    values = [
        (
            r["id"],
            r["document_id"],
            r["chunk_index"],
            r["chunk_text"],
            "[" + ",".join(str(float(x)) for x in r["embedding"]) + "]",
            r["model_name"],
            r["created_at"],
        )
        for r in rows
    ]

    with get_connection() as conn:
        with conn.cursor() as cur:
            execute_values(
                cur,
                sql,
                values,
                template="(%s,%s,%s,%s,%s::vector,%s,%s)",
                page_size=100,
            )
            n = cur.rowcount
        conn.commit()

    return n


def semantic_search(vector, top_k, schema, docs, embeds):
    value = "[" + ",".join(str(float(x)) for x in vector) + "]"

    sql = f"""
        SELECT
            d.id AS document_id,
            d.location,
            d.headline,
            d.narrative_text,
            e.chunk_text,
            1 - (e.embedding <=> %s::vector) AS similarity
        FROM "{schema}"."{embeds}" e
        JOIN "{schema}"."{docs}" d
            ON d.id = e.document_id
        ORDER BY e.embedding <=> %s::vector
        LIMIT %s
    """

    rows = run_query(sql, (value, value, top_k))

    return [
        {
            "document_id": r["document_id"],
            "location": r["location"],
            "headline": r["headline"],
            "narrative_text": r["narrative_text"],
            "chunk_text": r["chunk_text"],
            "similarity": float(r["similarity"]),
        }
        for r in rows
    ]
