import sqlite3
import numpy as np
from sentence_transformers import SentenceTransformer

# Load the local embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


class NPTELVectorDB:
    def __init__(self, db_path: str = "nptel_study.db"):
        self.db_path = db_path
        self.create_table()

    def _connect(self):
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def create_table(self):
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS knowledge_base (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        text TEXT,
                        source TEXT,
                        page INTEGER,
                        vector BLOB
                    )
                    """
                )
        finally:
            conn.close()

    def insert_chunks(self, chunks: list[dict]):
        """Converts text chunks into embeddings and stores them in SQLite."""
        if not chunks:
            return

        texts = [c["text"] for c in chunks]
        embeddings = embedding_model.encode(texts)

        conn = self._connect()
        try:
            with conn:
                for chunk, vec in zip(chunks, embeddings):
                    vec_blob = np.asarray(vec, dtype=np.float32).tobytes()
                    meta = chunk.get("metadata", {})
                    source = meta.get("source_file") or meta.get("source", "unknown")
                    page = meta.get("page_number") or meta.get("page", 0)
                    conn.execute(
                        "INSERT INTO knowledge_base (text, source, page, vector) VALUES (?, ?, ?, ?)",
                        (chunk["text"], source, page, vec_blob),
                    )
        finally:
            conn.close()

    def query_similarity(self, query_text: str, top_k: int = 4) -> list[dict]:
        """Calculates vectorized cosine similarity to retrieve matching chunks."""
        query_vec = embedding_model.encode(query_text).astype(np.float32)

        conn = self._connect()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT text, source, page, vector FROM knowledge_base")
            rows = cursor.fetchall()
        finally:
            conn.close()

        if not rows:
            return []

        texts, sources, pages, blobs = zip(*rows)
        db_vectors = np.array([np.frombuffer(b, dtype=np.float32) for b in blobs])

        dot_products = np.dot(db_vectors, query_vec)
        norm_query = np.linalg.norm(query_vec)
        norm_db = np.linalg.norm(db_vectors, axis=1)

        safe_norms = norm_db * norm_query
        safe_norms[safe_norms == 0] = 1e-10
        similarities = dot_products / safe_norms

        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "text": texts[idx],
                "metadata": {"source": sources[idx], "page": pages[idx]},
                "score": float(similarities[idx]),
            })

        return results
