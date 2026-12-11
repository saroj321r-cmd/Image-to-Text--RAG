from rank_bm25 import BM25Okapi
import chromadb
from chromadb.config import Settings
from config import CHROMA_DIR, COLLECTION_NAME, TOP_K
from embed import embed_texts

class HybridRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.bm25 = BM25Okapi([c["text"].lower().split() for c in chunks])
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False)
        )
        try:
            self.client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        self.collection = self.client.create_collection(
            name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )
        vectors = embed_texts([c["text"] for c in chunks])
        self.collection.add(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=vectors,
            metadatas=[{"page": c["page"], "source": c["source"]} for c in chunks]
        )
        self.id_to_chunk = {c["id"]: c for c in chunks}

    def dense_search(self, query, k=TOP_K):
        qvec = embed_texts([query])[0]
        result = self.collection.query(
            query_embeddings=[qvec], n_results=min(k, len(self.chunks))
        )
        ids = result["ids"][0]
        distances = result["distances"][0]
        return [(self.id_to_chunk[i], float(d)) for i, d in zip(ids, distances)]

    def hybrid_search(self, query, k=TOP_K, candidate_k=10):
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        bm25_order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        dense = self.dense_search(query, min(candidate_k, len(self.chunks)))
        dense_ids = [c["id"] for c, _ in dense]
        bm25_ids = [self.chunks[i]["id"] for i in bm25_order[:candidate_k]]
        # Reciprocal Rank Fusion
        fused = {}
        for ranking in (bm25_ids, dense_ids):
            for rank, chunk_id in enumerate(ranking, start=1):
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (60 + rank)
        ordered = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self.id_to_chunk[i] for i in ordered]

    def naive_search(self, query, k=TOP_K):
        return [c for c, _ in self.dense_search(query, k)]
