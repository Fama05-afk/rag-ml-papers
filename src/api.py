"""FastAPI service exposing the RAG pipeline as a /ask endpoint."""

import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .generation import RAGGenerator
load_dotenv()

app = FastAPI(
    title="Credit Scoring & Regulation RAG API",
    description="Ask questions grounded in a corpus of credit scoring and regulatory documents.",
    version="1.0.0",
)

generator: RAGGenerator | None = None


class AskRequest(BaseModel):
    question: str
    language: str = "en"


class AskResponse(BaseModel):
    query: str
    answer: str
    refused: bool
    sources: list[str]
    chunks_used: list[str]


@app.on_event("startup")
def load_generator() -> None:
    global generator
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")
    generator = RAGGenerator()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if generator is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized.")

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    result = generator.answer(request.question, language=request.language)
    return AskResponse(**result)