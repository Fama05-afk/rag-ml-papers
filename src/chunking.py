"""Chunk parsed documents using fixed-size and section-aware strategies."""

import json
import re
from pathlib import Path

import tiktoken

PROCESSED_DIR = Path("data/processed")
OUTPUT_DIR = Path("data/chunks")

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
MAX_SECTION_SIZE = 1000
MIN_SECTION_SIZE = 50

ENCODER = tiktoken.get_encoding("cl100k_base")

# Document type assignment. Fixed manually since the corpus is small and
# known in advance each source has a distinct structural grammar that no
# single regex can capture without producing false negatives.
DOC_TYPE_MAP = {
    "01_BaselIII_FinalisingPostCrisisReforms_2017.pdf": "us_regulatory",
    "02_Ayari_Guetari_Kraiem_SLR_CreditScoring_2026.pdf": "academic",
    "03_EBA_Guidelines_PD_LGD_2017.pdf": "academic",
    "04_EU_AI_Act_Annexe_III_2024_1689.pdf": "eu_legal",
    "05_Hardt_Price_Srebro_EqualityOfOpportunity_2016.pdf": "academic",
    "06_Lundberg_Lee_SHAP_2017.pdf": "academic",
    "07_Kozodoi_Jacob_Lessmann_FairnessCreditScoring_2022.pdf": "academic",
    "08_Bellotti_Crook_SVM_CreditScoring_2009.pdf": "academic",
    "09_Lessmann_et_al_Benchmarking_2015.pdf": "academic",
    "10_SR26-2_ModelRiskManagement_Fed_OCC_FDIC_2026.pdf": "us_regulatory",
    "11_ElAlami_Mouiha_Hafid_ElHilaliAlaoui_ComputationalFinanceSLR_2026.pdf": "academic",
}

SECTION_PATTERNS = {
    # Academic papers and numbered reports: decimal subsection numbering
    # ("2.1 Methodology"), single-level numbering ("1. Executive summary",
    # "3 Results"), and canonical headers. [ \t]+ (not \s+) between the
    # number and the title prevents a lone page number on one line from
    # matching against a title on the next line.
    "academic": re.compile(
        r"^(?:\d{1,2}(?:\.\d{1,2})+[ \t]+[A-Z][a-zA-Z][^\n]{2,120}"
        r"|\d{1,2}\.?[ \t]+[A-Z][a-zA-Z][^\n]{2,120}"
        r"|Abstract|Introduction|Conclusion|References|Acknowledgements?)$",
        re.MULTILINE,
    ),
    # EU legislative texts: Article/Annex/Chapter/Title headers, which are
    # frequently split from their descriptive title across two lines, so the
    # pattern matches the marker line alone rather than marker+title together.
    "eu_legal": re.compile(
        r"^(?:Article\s+\d+[a-z]?"
        r"|ANNEX\s+[IVXLCDM]+"
        r"|CHAPTER\s+[IVXLCDM]+"
        r"|TITLE\s+[IVXLCDM]+"
        r"|Recital\s+\(\d+\))$",
        re.MULTILINE,
    ),
    # US regulatory / prudential texts: numbered Sections and Parts, plus
    # lettered/numbered paragraph markers common to Fed/OCC/FDIC and BCBS text.
    "us_regulatory": re.compile(
        r"^(?:Section\s+[IVXLCDM]+(?:\.[A-Z])?\.?\s+[A-Z][a-zA-Z].{3,80}"
        r"|Part\s+\d+\.\s+[A-Z][a-zA-Z].{3,80}"
        r"|Paragraph\s+\d+"
        r"|[IVXLCDM]+\.\s+[A-Z][a-zA-Z].{3,80})$",
        re.MULTILINE,
    ),
}


def get_doc_type(source_file: str) -> str:
    try:
        return DOC_TYPE_MAP[source_file]
    except KeyError:
        raise KeyError(
            f"'{source_file}' is not in DOC_TYPE_MAP. Add it explicitly — "
            f"falling back to a default would silently mis-chunk this document."
        ) from None


def count_tokens(text: str) -> int:
    return len(ENCODER.encode(text))


def split_recursive(text: str, chunk_size: int, overlap: int) -> list[str]:
    separators = ["\n\n", "\n", ". ", " "]
    return _split_by_separators(text, separators, chunk_size, overlap)


def _split_by_separators(
    text: str, separators: list[str], chunk_size: int, overlap: int
) -> list[str]:
    if count_tokens(text) <= chunk_size:
        return [text] if text.strip() else []

    if not separators:
        return _split_by_tokens(text, chunk_size, overlap)

    separator = separators[0]
    parts = text.split(separator)

    chunks = []
    current = ""

    for part in parts:
        candidate = current + separator + part if current else part
        if count_tokens(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if count_tokens(part) > chunk_size:
                chunks.extend(
                    _split_by_separators(part, separators[1:], chunk_size, overlap)
                )
                current = ""
            else:
                current = part

    if current:
        chunks.append(current)

    return _apply_overlap(chunks, overlap)


def _split_by_tokens(text: str, chunk_size: int, overlap: int) -> list[str]:
    tokens = ENCODER.encode(text)
    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(tokens), step):
        chunk_tokens = tokens[start : start + chunk_size]
        chunks.append(ENCODER.decode(chunk_tokens))

    return chunks


def _apply_overlap(chunks: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    overlapped = [chunks[0]]
    for i in range(1, len(chunks)):
        prev_tokens = ENCODER.encode(chunks[i - 1])
        overlap_text = ENCODER.decode(prev_tokens[-overlap:])
        overlapped.append(overlap_text + " " + chunks[i])

    return overlapped


def chunk_fixed_size(full_text: str, source_file: str) -> list[dict]:
    raw_chunks = split_recursive(full_text, CHUNK_SIZE, CHUNK_OVERLAP)

    return [
        {
            "chunk_id": f"{source_file}::fixed::{i}",
            "source_file": source_file,
            "strategy": "fixed",
            "chunk_index": i,
            "text": chunk,
            "num_tokens": count_tokens(chunk),
        }
        for i, chunk in enumerate(raw_chunks)
    ]


def chunk_by_section(full_text: str, source_file: str) -> list[dict]:
    doc_type = get_doc_type(source_file)
    pattern = SECTION_PATTERNS[doc_type]
    matches = list(pattern.finditer(full_text))

    if not matches:
        return chunk_fixed_size(full_text, source_file)

    sections = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_text)
        sections.append(full_text[start:end].strip())

    chunks = []
    for section in sections:
        if count_tokens(section) > MAX_SECTION_SIZE:
            sub_chunks = split_recursive(section, CHUNK_SIZE, CHUNK_OVERLAP)
            chunks.extend(c for c in sub_chunks if count_tokens(c) >= MIN_SECTION_SIZE)
        elif count_tokens(section) >= MIN_SECTION_SIZE:
            chunks.append(section)
        # else: discarded likely a table-of-contents entry or stray
        # heading match with no substantial content before the next match.

    return [
        {
            "chunk_id": f"{source_file}::section::{i}",
            "source_file": source_file,
            "strategy": "section",
            "doc_type": doc_type,
            "chunk_index": i,
            "text": chunk,
            "num_tokens": count_tokens(chunk),
        }
        for i, chunk in enumerate(chunks)
        if chunk.strip()
    ]


def process_all_documents() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_files = sorted(PROCESSED_DIR.glob("*.json"))

    if not json_files:
        print(f"No processed documents found in {PROCESSED_DIR}")
        return

    for json_path in json_files:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        source_file = data["source_file"]
        full_text = data["full_text"]

        fixed_chunks = chunk_fixed_size(full_text, source_file)
        section_chunks = chunk_by_section(full_text, source_file)

        output = {
            "source_file": source_file,
            "doc_type": get_doc_type(source_file),
            "fixed_chunks": fixed_chunks,
            "section_chunks": section_chunks,
        }

        output_path = OUTPUT_DIR / f"{json_path.stem}_chunks.json"
        output_path.write_text(
            json.dumps(output, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(
            f"{source_file} [{get_doc_type(source_file)}]: "
            f"{len(fixed_chunks)} fixed chunks, {len(section_chunks)} section chunks"
        )


if __name__ == "__main__":
    process_all_documents()