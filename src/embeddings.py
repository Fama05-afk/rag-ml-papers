"""Generate sentence embeddings for section-aware chunked documents."""

import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

CHUNKS_DIR = Path("data/chunks")
OUTPUT_DIR = Path("data/embeddings")

MODEL_NAME = "all-MiniLM-L6-v2"


def load_all_chunks() -> list[dict]:
    all_chunks = []
    for chunk_file in sorted(CHUNKS_DIR.glob("*_chunks.json")):
        data = json.loads(chunk_file.read_text(encoding="utf-8"))
        all_chunks.extend(data["section_chunks"])
    return all_chunks


def embed_chunks(chunks: list[dict], model: SentenceTransformer) -> list[dict]:
    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(texts, show_progress_bar=True, batch_size=32)

    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector.tolist()

    return chunks


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    chunks = load_all_chunks()
    print(f"Loaded {len(chunks)} section chunks total")

    model = SentenceTransformer(MODEL_NAME)
    embedded_chunks = embed_chunks(chunks, model)

    output_path = OUTPUT_DIR / "section_embeddings.json"
    output_path.write_text(
        json.dumps(embedded_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Saved {len(embedded_chunks)} embedded chunks to {output_path}")


if __name__ == "__main__":
    main()