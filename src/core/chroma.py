"""
Resolve Chroma collection handles from the client stored on app.state.

Called per-request so handles are never stale. If Chroma restarts and
collections are recreated, the next request gets fresh handles
automatically.
"""


def get_collections(app_state):
    """Returns (essays_col, questions_col) from app_state.chroma_client."""
    client = app_state.chroma_client
    essays_col    = client.get_collection("essays",    embedding_function=None)
    questions_col = client.get_collection("questions", embedding_function=None)
    return essays_col, questions_col


def count_rows(app_state) -> dict[str, int]:
    """
    Rows per collection, e.g. {"essays": 1430, "questions": 1430}.

    Blocking network calls: from async code, run it in a worker thread.
    Raises if a collection does not exist (ingest never ran).
    """
    essays_col, questions_col = get_collections(app_state)
    return {"essays": essays_col.count(), "questions": questions_col.count()}
