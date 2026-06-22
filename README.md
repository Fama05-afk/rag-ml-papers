# Credit Scoring & Regulation RAG

![Demo](docs/demo.gif)

A Retrieval-Augmented Generation system that answers questions about credit scoring using a verified academic and regulatory corpus. Every answer cites its sources, and the system declines to answer when the question falls outside the corpus.

This project complements [home-credit-risk](#), an MLOps project on credit default prediction.

## Corpus

11 original PDF documents covering three distinct structural formats:

- **US regulatory texts**: Basel III (2017), SR 26-2, Model Risk Management, Fed/OCC/FDIC (2026)
- **EU legal texts**: EU AI Act, Annex III (2024/1689), EBA Guidelines on PD/LGD (2017)
- **Academic papers**: SHAP (Lundberg & Lee, 2017), Equality of Opportunity (Hardt, Price & Srebro, 2016), Fairness in Credit Scoring (Kozodoi, Jacob & Lessmann, 2022), SVM Credit Scoring (Bellotti & Crook, 2009), Benchmarking (Lessmann et al., 2015), and two recent systematic literature reviews (2026)

## Pipeline architecture

PDF, then parsing, then chunking, then embeddings, then Qdrant indexing, then hybrid retrieval, then generation.

1. `src/parsing.py`: PyMuPDF extraction page by page, with typographic ligature correction
2. `src/chunking.py`: section aware chunking with dispatch by document type (academic, eu_legal, us_regulatory). Each structural grammar has its own section detection regex, with a fixed size fallback
3. `src/embeddings.py`: all-MiniLM-L6-v2 (sentence-transformers), 384 dimensions
4. `src/indexing.py`: Qdrant indexing (local Docker), cosine distance
5. `src/retrieval.py`: hybrid retrieval combining dense search (Qdrant) and sparse search (BM25) through Reciprocal Rank Fusion, followed by cross-encoder reranking (ms-marco-MiniLM-L-12-v2)
6. `src/generation.py`: generation through the Anthropic API, with mandatory citation in the [source_file] format, a structured refusal flag (STATUS: ANSWERED or REFUSED) when the context cannot answer the question, and support for both English and French output

## Interfaces

- `src/api.py`: FastAPI service with /ask and /health endpoints
- `app.py`: Streamlit chat interface, calling the API over HTTP, with a response language selector

## Evaluation

RAGAS evaluation on 9 questions plus 2 out of scope questions used to validate the refusal behavior, with Claude as the judge LLM.

| Metric | Score |
|---|---|
| Faithfulness | 0.948 |
| Answer Relevancy | 0.900 |
| Context Precision | 0.726 |
| Context Recall | 1.000 |

Known limitation: Context Precision is pulled down on 3 of 9 questions by bibliography sections present in the retrieved chunks (reference lists cited within academic papers). This does not affect the faithfulness of generated answers, which stays high on these same questions. This was documented rather than fixed, since it has no real impact on answer quality.

## Setup

Two separate virtual environments are used.

`venv` (Python 3.14) runs the main pipeline, the API, and the interface.

`venv_ragas` (Python 3.11) is used only for RAGAS evaluation. It is kept separate because ragas depends on scikit-network, which has no precompiled wheel for Python 3.14 on Windows and requires the C++ Build Tools to compile from source.

```powershell
python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt

py -3.11 -m venv venv_ragas
.\venv_ragas\Scripts\Activate
pip install -r requirements-eval.txt
```

Environment variables, in a .env file at the project root:

```
ANTHROPIC_API_KEY=sk-ant-...
```

Qdrant must be running locally through Docker:

```powershell
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 -v "${PWD}/qdrant_storage:/qdrant/storage" qdrant/qdrant
```

## Running the pipeline

```powershell
python src\parsing.py
python src\chunking.py
python src\embeddings.py
python src\indexing.py
```

## Running the application

```powershell
uvicorn src.api:app --reload
```

In a second terminal:

```powershell
streamlit run app.py
```

## Running the evaluation again

```powershell
.\venv\Scripts\Activate
python generate_eval_dataset.py

.\venv_ragas\Scripts\Activate
python evaluate_ragas.py
```