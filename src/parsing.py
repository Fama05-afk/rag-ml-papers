"""Extract text from corpus PDFs using PyMuPDF and save structured JSON output."""

import json
from pathlib import Path

import fitz
from tqdm import tqdm

RAW_PDF_DIR = Path("data/raw_pdfs")
OUTPUT_DIR = Path("data/processed")

LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}


def fix_ligatures(text: str) -> str:
    for ligature, replacement in LIGATURE_MAP.items():
        text = text.replace(ligature, replacement)
    return text


def extract_pdf_text(pdf_path: Path) -> dict:
    doc = fitz.open(pdf_path)

    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = fix_ligatures(page.get_text("text").strip())
        pages.append({"page_number": page_num, "text": text})

    full_text = "\n\n".join(p["text"] for p in pages if p["text"])

    doc.close()

    return {
        "source_file": pdf_path.name,
        "num_pages": len(pages),
        "total_chars": len(full_text),
        "pages": pages,
        "full_text": full_text,
    }


def process_all_pdfs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(RAW_PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {RAW_PDF_DIR}")
        return

    for pdf_path in tqdm(pdf_files, desc="Parsing PDFs"):
        try:
            result = extract_pdf_text(pdf_path)
            output_path = OUTPUT_DIR / f"{pdf_path.stem}.json"
            output_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            print(f"Failed to parse {pdf_path.name}: {e}")


if __name__ == "__main__":
    process_all_pdfs()