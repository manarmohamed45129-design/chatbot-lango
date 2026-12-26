"""
CONCEPT: Long-term memory
-------------------------
A store holds facts that outlive a single conversation and are shared ACROSS
threads (the checkpointer, by contrast, is per-thread short-term memory).

Data layout: namespace (tuple, like a folder) -> key -> value.
Here: (user_id, "profile") -> "<kind>:<value>" -> {"kind", "value"}.

kind is one of:
  level     - the user's current level      ("Spanish A2", "English B1")
  goal      - what they are working toward  ("IELTS 7 in 3 months", "travel to Italy")
  interest  - topics that keep them going   ("football", "anime", "cooking")
  weakness  - something they struggle with  ("listening", "verb tenses")

The app uses a SQLite store (file: LINGO_DB, default lingo.db), so the profile
and review cards survive restarts.
"""
import os
import sqlite3

from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore

KINDS = ("level", "goal", "interest", "weakness")

# One shared instance for the running app (graph + UI read the same dict).
def _postgres(uri: str):
    from psycopg import Connection
    from psycopg.rows import dict_row

    return Connection.connect(uri, autocommit=True, prepare_threshold=0, row_factory=dict_row)


def _open_store() -> BaseStore:
    if os.getenv("POSTGRES_URI"):
        from langgraph.store.postgres import PostgresStore

        st = PostgresStore(_postgres(os.environ["POSTGRES_URI"]))
        st.setup()
        return st
    conn = sqlite3.connect(
        os.getenv("LINGO_DB", "lingo.db"), check_same_thread=False, isolation_level=None
    )
    st = SqliteStore(conn)
    st.setup()
    return st


store: BaseStore = _open_store()


def open_checkpointer():
    """PostgresSaver when POSTGRES_URI is set; None means in-memory MemorySaver."""
    uri = os.getenv("POSTGRES_URI")
    if not uri:
        return None
    from langgraph.checkpoint.postgres import PostgresSaver
    saver = PostgresSaver(_postgres(uri))
    saver.setup()  # creates the checkpoint tables on the first run
    return saver


def get_profile(user_id: str, st: BaseStore | None = None) -> list[dict]:
    st = st or store
    return [item.value for item in st.search((user_id, "profile"))]


def save_fact(user_id: str, kind: str, value: str, st: BaseStore | None = None) -> None:
    """Write one profile fact; re-stating the same fact updates, not duplicates."""
    st = st or store
    value = value.strip()
    st.put((user_id, "profile"), f"{kind}:{value.lower()}", {"kind": kind, "value": value})
