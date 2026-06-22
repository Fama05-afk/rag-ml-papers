"""Generate grounded answers from retrieved chunks, with mandatory source
citation and refusal when the corpus has no relevant information."""

import os
from pathlib import Path

import anthropic

from .retrieval import HybridRetriever

GENERATION_MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 1024
TOP_K_CONTEXT = 5

SYSTEM_PROMPT = """You are a credit scoring and regulation research assistant. \
You answer questions strictly using the provided context excerpts, which come \
from academic papers and regulatory texts on credit scoring.

Rules:
- Answer only using information found in the provided context.
- Every claim must be followed by a citation in the format [source_file].
- If the context does not contain enough information to answer the question, \
say so explicitly and do not attempt to answer from general knowledge.
- Be precise and concise. Do not pad the answer with generic statements.

Response format:
Start your response with exactly one of these two markers on its own line:
STATUS: ANSWERED
STATUS: REFUSED
Then a blank line, then your response."""

LANGUAGE_INSTRUCTION = (
    "\n- Write your entire response in {language}, regardless of the language "
    "of the source context, while keeping citations in the format [source_file] unchanged."
)


LANGUAGE_NAMES = {
    "en": "English",
    "fr": "French",
}

def build_context(chunks: list[dict]) -> str:
    blocks = []
    for chunk in chunks:
        blocks.append(f"[{chunk['source_file']}]\n{chunk['text']}")
    return "\n\n---\n\n".join(blocks)


def build_user_message(query: str, context: str) -> str:
    return (
        f"Context excerpts:\n\n{context}\n\n"
        f"---\n\n"
        f"Question: {query}"
    )


class RAGGenerator:
    def __init__(self) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY environment variable is not set."
            )

        self.client = anthropic.Anthropic(api_key=api_key)
        self.retriever = HybridRetriever()

    
    
    def answer(self, query: str, language: str = "en") -> dict:
        chunks = self.retriever.search(query, top_k=TOP_K_CONTEXT)
        context = build_context(chunks)
        user_message = build_user_message(query, context)

        system_prompt = SYSTEM_PROMPT
        if language in LANGUAGE_NAMES:
            language_line = LANGUAGE_INSTRUCTION.format(language=LANGUAGE_NAMES[language])
            system_prompt = SYSTEM_PROMPT.replace(
                "\nResponse format:", language_line + "\n\nResponse format:"
            )

        response = self.client.messages.create(
            model=GENERATION_MODEL,
            max_tokens=MAX_TOKENS,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )

        raw_text = response.content[0].text
        refused = raw_text.startswith("STATUS: REFUSED")
        answer_text = raw_text.split("\n\n", 1)[-1] if "\n\n" in raw_text else raw_text

        return {
            "query": query,
            "answer": answer_text,
            "refused": refused,
            "sources": [] if refused else sorted({chunk["source_file"] for chunk in chunks}),
            "chunks_used": [] if refused else [chunk["chunk_id"] for chunk in chunks],
        }


def main() -> None:
    generator = RAGGenerator()

    queries = [
        "What is the SHAP value used for in machine learning interpretability?",
        "What is the capital of France?",
    ]

    for query in queries:
        result = generator.answer(query)
        print(f"\n{'=' * 70}")
        print(f"QUERY: {result['query']}")
        print("=" * 70)
        print(f"\nSTATUS: {'REFUSED' if result['refused'] else 'ANSWERED'}")
        print(f"\nANSWER:\n{result['answer']}")
        print(f"\nSOURCES: {result['sources']}")


if __name__ == "__main__":
    main()