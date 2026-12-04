"""Persistence: SQLite by default, PostgreSQL when DATABASE_URL (or POSTGRES_URL) is set.

Only de-identified text is stored. On serverless hosts without a database URL the SQLite file
lives in /tmp (ephemeral); connect Postgres (e.g. Neon on Vercel) for durable storage.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DB_URL = os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL")
SERVERLESS = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
SQLITE_PATH = os.environ.get("CURANOTE_DB") or ("/tmp/curanote.db" if SERVERLESS else str(Path(__file__).resolve().parent.parent / "curanote.db"))
BACKEND = "postgres" if DB_URL else "sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id {pk},
    created_at TEXT NOT NULL,
    title TEXT NOT NULL,
    note_text TEXT NOT NULL,
    problems INTEGER NOT NULL DEFAULT 0,
    medications INTEGER NOT NULL DEFAULT 0,
    allergies INTEGER NOT NULL DEFAULT 0,
    entities INTEGER NOT NULL DEFAULT 0,
    result_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS concept_mentions (
    analysis_id INTEGER NOT NULL,
    concept_key TEXT NOT NULL,
    concept_name TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mentions_concept ON concept_mentions (entity_type, concept_key);
"""


@contextmanager
def connect():
    if BACKEND == "postgres":
        import psycopg
        conn = psycopg.connect(DB_URL)
    else:
        conn = sqlite3.connect(SQLITE_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _q(sql: str) -> str:
    return sql.replace("?", "%s") if BACKEND == "postgres" else sql


def init_db() -> None:
    pk = "SERIAL PRIMARY KEY" if BACKEND == "postgres" else "INTEGER PRIMARY KEY AUTOINCREMENT"
    with connect() as conn:
        cur = conn.cursor()
        for stmt in SCHEMA.format(pk=pk).split(";"):
            if stmt.strip():
                cur.execute(stmt)


def save_analysis(title: str, result: dict) -> int:
    s = result["summary"]
    row = (datetime.now(timezone.utc).isoformat(timespec="seconds"), title[:200], result["text"],
           len(s["problems"]), len(s["medications"]), len(s["allergies"]), len(result["entities"]), json.dumps(result))
    with connect() as conn:
        cur = conn.cursor()
        sql = "INSERT INTO analyses (created_at, title, note_text, problems, medications, allergies, entities, result_json) VALUES (?,?,?,?,?,?,?,?)"
        if BACKEND == "postgres":
            cur.execute(_q(sql) + " RETURNING id", row)
            new_id = cur.fetchone()[0]
        else:
            cur.execute(sql, row)
            new_id = cur.lastrowid
        mentions = [(new_id, e["concept"]["key"], e["concept"]["name"], e["type"], e["assertion"]["status"])
                    for e in result["entities"] if e.get("concept")]
        if mentions:
            cur.executemany(_q("INSERT INTO concept_mentions VALUES (?,?,?,?,?)"), mentions)
    return int(new_id)


def list_analyses(limit: int = 50) -> list[dict]:
    with connect() as conn:
        cur = conn.cursor()
        cur.execute(_q("SELECT id, created_at, title, problems, medications, allergies, entities FROM analyses ORDER BY id DESC LIMIT ?"), (limit,))
        cols = ["id", "created_at", "title", "problems", "medications", "allergies", "entities"]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


def get_analysis(analysis_id: int) -> dict | None:
    with connect() as conn:
        cur = conn.cursor()
        cur.execute(_q("SELECT id, created_at, title, result_json FROM analyses WHERE id = ?"), (analysis_id,))
        r = cur.fetchone()
    if not r:
        return None
    result = json.loads(r[3])
    result.update({"id": r[0], "created_at": r[1], "title": r[2]})
    return result


def delete_analysis(analysis_id: int) -> bool:
    with connect() as conn:
        cur = conn.cursor()
        cur.execute(_q("DELETE FROM concept_mentions WHERE analysis_id = ?"), (analysis_id,))
        cur.execute(_q("DELETE FROM analyses WHERE id = ?"), (analysis_id,))
        return cur.rowcount > 0


def stats() -> dict:
    with connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM analyses")
        total = cur.fetchone()[0]
        out = {"documents": total, "backend": BACKEND}
        for typ, label in (("DISEASE", "top_problems"), ("MEDICATION", "top_medications"), ("ALLERGEN", "top_allergens"), ("SYMPTOM", "top_symptoms")):
            cur.execute(_q("""SELECT concept_name, COUNT(DISTINCT analysis_id) AS n FROM concept_mentions
                              WHERE entity_type = ? AND status IN ('present', 'possible', 'historical')
                              GROUP BY concept_name ORDER BY n DESC LIMIT 8"""), (typ,))
            out[label] = [{"name": n, "documents": c} for n, c in cur.fetchall()]
    return out
