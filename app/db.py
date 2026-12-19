"""Journal d'utilisation (SQLite) pour le dashboard.

Respect de la vie privée : on n'enregistre JAMAIS le texte saisi par l'utilisateur ni ses symptômes,
seulement le module utilisé, la langue, le résultat principal et le temps de réponse.
"""
import sqlite3
import threading
import time
from contextlib import contextmanager

from .config import settings

_lock = threading.Lock()
SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    module TEXT NOT NULL,          -- chat | symptoms | annotation | report
    lang TEXT,
    result TEXT,                   -- maladie la plus probable, mode du chatbot, ...
    urgency TEXT,
    emergency INTEGER DEFAULT 0,
    latency_ms REAL
);
"""


@contextmanager
def connect():
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(settings.db_path)
    try:
        con.executescript(SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def log_event(module: str, lang: str = "", result: str = "", urgency: str = "", emergency: bool = False,
              latency_ms: float = 0.0) -> None:
    try:
        with _lock, connect() as con:
            con.execute("INSERT INTO events (ts, module, lang, result, urgency, emergency, latency_ms) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (time.time(), module, lang, result, urgency, int(emergency), round(latency_ms, 1)))
    except sqlite3.Error:
        pass  # le journal ne doit jamais faire échouer une requête


def fetch_events(limit: int = 5000) -> list[dict]:
    with connect() as con:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM events ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]
