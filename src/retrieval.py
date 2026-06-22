"""Hybrid retrieval combining dense (Qdrant) and sparse (BM25) search,
merged via Reciprocal Rank Fusion, then refined with cross-encoder reranking."""

import json
import re
from pathlib import Path

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBEDDINGS_PATH = Path("data/embeddings/section_embeddings.json")

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "credit_scoring_docs"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-12-v2"

DENSE_TOP_K = 20
SPARSE_TOP_K = 20
RRF_K = 60
RERANK_CANDIDATES = 20


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRetriever:
    def __init__(self) -> None:
        self.chunks = json.loads(EMBEDDINGS_PATH.read_text(encoding="utf-8"))
        self.chunk_by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}

        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.reranker = CrossEncoder(RERANKER_MODEL_NAME)
        self.qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

        tokenized_corpus = [tokenize(chunk["text"]) for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def dense_search(self, query: str) -> list[str]:
        query_vector = self.embedding_model.encode(query).tolist()
        results = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=DENSE_TOP_K,
        ).points
        return [point.payload["chunk_id"] for point in results]

    def sparse_search(self, query: str) -> list[str]:
        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:SPARSE_TOP_K]
        return [self.chunks[i]["chunk_id"] for i in ranked_indices]

    def fuse_rrf(self, ranked_lists: list[list[str]]) -> list[str]:
        scores: dict[str, float] = {}
        for ranked_list in ranked_lists:
            for rank, chunk_id in enumerate(ranked_list):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)

        return sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)


    def rerank(self, query: str, chunk_ids: list[str]) -> list[str]:
        candidates = chunk_ids[:RERANK_CANDIDATES]
        pairs = [(query, self.chunk_by_id[chunk_id]["text"]) for chunk_id in candidates]
        scores = self.reranker.predict(pairs)

        print("\n  --- raw reranker scores (before sort) ---")
        for chunk_id, score in zip(candidates, scores):
            print(f"    {score:.4f} | {chunk_id}")

        reranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [chunk_id for chunk_id, _ in reranked]

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        dense_ids = self.dense_search(query)
        sparse_ids = self.sparse_search(query)
        fused_ids = self.fuse_rrf([dense_ids, sparse_ids])
        reranked_ids = self.rerank(query, fused_ids)

        return [self.chunk_by_id[chunk_id] for chunk_id in reranked_ids[:top_k]]


def main() -> None:
    retriever = HybridRetriever()

    query = "What is the SHAP value used for in machine learning interpretability?"
    results = retriever.search(query, top_k=5)

    print(f"QUERY: {query}\n")
    for rank, chunk in enumerate(results, start=1):
        print(f"#{rank} | {chunk['source_file']} | {chunk['chunk_id']}")
        print(f"  {chunk['text'][:150]!r}\n")


if __name__ == "__main__":
    main()