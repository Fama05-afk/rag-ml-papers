"""Index section-aware embedded chunks into a Qdrant collection."""

import json
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

EMBEDDINGS_PATH = Path("data/embeddings/section_embeddings.json")

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "credit_scoring_docs"
VECTOR_SIZE = 384


def load_embedded_chunks() -> list[dict]:
    return json.loads(EMBEDDINGS_PATH.read_text(encoding="utf-8"))



def create_collection(client: QdrantClient) -> None:
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

def build_points(chunks: list[dict]) -> list[PointStruct]:
    points = []
    for idx, chunk in enumerate(chunks):
        points.append(
            PointStruct(
                id=idx,
                vector=chunk["embedding"],
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "source_file": chunk["source_file"],
                    "doc_type": chunk["doc_type"],
                    "chunk_index": chunk["chunk_index"],
                    "text": chunk["text"],
                    "num_tokens": chunk["num_tokens"],
                },
            )
        )
    return points


def main() -> None:
    chunks = load_embedded_chunks()
    print(f"Loaded {len(chunks)} embedded chunks")

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    create_collection(client)
    print(f"Created collection '{COLLECTION_NAME}' (size={VECTOR_SIZE}, distance=Cosine)")

    points = build_points(chunks)
    client.upsert(collection_name=COLLECTION_NAME, points=points)

    count = client.count(collection_name=COLLECTION_NAME).count
    print(f"Indexed {count} points into '{COLLECTION_NAME}'")


if __name__ == "__main__":
    main()