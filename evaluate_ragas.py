"""Compute RAGAS metrics (faithfulness, answer relevancy, context precision,
context recall) on the generated evaluation dataset, using Claude as the
judge LLM."""

import json
import os
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from datasets import Dataset
from langchain_anthropic import ChatAnthropic
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

DATASET_PATH = Path("data/eval/eval_dataset.json")
OUTPUT_PATH = Path("data/eval/ragas_results.json")

JUDGE_MODEL = "claude-sonnet-4-6"


def load_eval_dataset() -> Dataset:
    records = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    scoreable = [r for r in records if not r["refused"]]

    return Dataset.from_dict({
        "question": [r["question"] for r in scoreable],
        "answer": [r["answer"] for r in scoreable],
        "contexts": [r["contexts"] for r in scoreable],
        "ground_truth": [r["ground_truth"] for r in scoreable],
    }), [r["id"] for r in scoreable]


def main() -> None:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")

    dataset, ids = load_eval_dataset()
    print(f"Evaluating {len(dataset)} scoreable records: {ids}")


    judge_llm = ChatAnthropic(model=JUDGE_MODEL, api_key=api_key)
    judge_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    results = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )

    df = results.to_pandas()
    df.insert(0, "id", ids)

    print("\n" + df.to_string(index=False))

    output = {
        "per_question": df.to_dict(orient="records"),
        "averages": {
            "faithfulness": float(df["faithfulness"].mean()),
            "answer_relevancy": float(df["answer_relevancy"].mean()),
            "context_precision": float(df["context_precision"].mean()),
            "context_recall": float(df["context_recall"].mean()),
        },
    }

    OUTPUT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved results to {OUTPUT_PATH}")
    print(f"\nAverages: {output['averages']}")


if __name__ == "__main__":
    main()