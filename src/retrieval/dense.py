"""Dense search: cosine distance over the vector column, with an optional report_id pre-filter."""


def dense_search(index, vector, allowed, k):
    """Return [(chunk_id, cosine_distance)] best first. allowed=None means no filter."""
    q = index.table.search(vector).distance_type("cosine")
    if allowed is not None:
        quoted = ", ".join("'" + i.replace("'", "''") + "'" for i in allowed)
        q = q.where(f"report_id IN ({quoted})", prefilter=True)
    return [(r["id"], r["_distance"]) for r in q.select(["id", "_distance"]).limit(k).to_list()]
