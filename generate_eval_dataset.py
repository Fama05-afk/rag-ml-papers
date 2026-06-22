"""Run the test question set through the full RAG pipeline and save the
results — question, generated answer, retrieved contexts, ground truth —
in a format ready for RAGAS evaluation."""

import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from generation import RAGGenerator

QUESTIONS_PATH = Path("data/eval/test_questions.json")
OUTPUT_PATH = Path("data/eval/eval_dataset.json")

questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
generator = RAGGenerator()

eval_records = []

for q in questions:
    result = generator.answer(q["question"])

    contexts = [
        generator.retriever.chunk_by_id[chunk_id]["text"]
        for chunk_id in result["chunks_used"]
    ] if not result["refused"] else []

    eval_records.append({
        "id": q["id"],
        "question": q["question"],
        "answer": result["answer"],
        "contexts": contexts,
        "ground_truth": q["ground_truth"],
        "refused": result["refused"],
        "doc_type": q["doc_type"],
    })

    print(f"{q['id']} | refused={result['refused']} | {len(contexts)} contexts")

OUTPUT_PATH.write_text(
    json.dumps(eval_records, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(f"\nSaved {len(eval_records)} records to {OUTPUT_PATH}")