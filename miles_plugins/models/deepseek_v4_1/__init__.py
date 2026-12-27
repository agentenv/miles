import os


def indexer_query_chunk() -> int:
    return int(os.environ.get("MILES_DSV41_INDEXER_QUERY_CHUNK", "2048"))
