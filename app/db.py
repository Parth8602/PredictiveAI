"""SQLite by default; PostgreSQL selected through DATABASE_URL."""
import os, sqlite3, json
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
PG=os.getenv('DATABASE_URL','')
@contextmanager
def connection():
    if PG:
        import psycopg
        conn=psycopg.connect(PG)
    else:
        conn=sqlite3.connect(ROOT/'data'/'history.sqlite3',timeout=15)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

def init():
    with connection() as c:
        pk='BIGSERIAL PRIMARY KEY' if PG else 'INTEGER PRIMARY KEY AUTOINCREMENT'
        c.execute(f'CREATE TABLE IF NOT EXISTS predictions (id {pk}, created TEXT NOT NULL, payload TEXT NOT NULL)')

def insert(payload):
    with connection() as c:
        marker='%s' if PG else '?'
        args=(datetime.now(timezone.utc).isoformat(),json.dumps(payload))
        cur=c.execute(f'INSERT INTO predictions (created,payload) VALUES ({marker},{marker})'+(' RETURNING id' if PG else ''),args)
        return cur.fetchone()[0] if PG else cur.lastrowid

def history(limit=100):
    with connection() as c:
        marker='%s' if PG else '?'
        rows=c.execute(f'SELECT id,created,payload FROM predictions ORDER BY id DESC LIMIT {marker}',(limit,)).fetchall()
    return [{'id':r[0],'created':r[1],**json.loads(r[2])} for r in rows]

def get(id):
    with connection() as c:
        marker='%s' if PG else '?'
        row=c.execute(f'SELECT id,created,payload FROM predictions WHERE id={marker}',(id,)).fetchone()
    return {'id':row[0],'created':row[1],**json.loads(row[2])} if row else None
