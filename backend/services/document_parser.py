import csv
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader


def extract_text(file_path: Path) -> str:
    """
    Extract readable text from PDF, DOCX, CSV, or TXT files.

    Args:
        file_path: Path of the uploaded document.

    Returns:
        Extracted text as a string.
    """

    extension = file_path.suffix.lower()

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # PDF parsing
    if extension == ".pdf":
        reader = PdfReader(str(file_path))

        extracted_pages = []

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                extracted_pages.append(page_text)

        return "\n".join(extracted_pages)

    # DOCX parsing
    elif extension == ".docx":
        document = DocxDocument(str(file_path))

        extracted_text = []

        # Extract normal paragraphs.
        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                extracted_text.append(paragraph.text)

        # Extract text from tables.
        for table in document.tables:
            for row in table.rows:
                row_text = []

                for cell in row.cells:
                    row_text.append(cell.text)

                extracted_text.append(" | ".join(row_text))

        return "\n".join(extracted_text)

    # CSV parsing
    elif extension == ".csv":
        extracted_rows = []

        with open(
            file_path,
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as csv_file:
            reader = csv.reader(csv_file)

            for row in reader:
                extracted_rows.append(" | ".join(row))

        return "\n".join(extracted_rows)

    # TXT parsing
    elif extension == ".txt":
        try:
            return file_path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            return file_path.read_text(encoding="cp1252")

    else:
        raise ValueError(f"Unsupported file format: {extension}")
