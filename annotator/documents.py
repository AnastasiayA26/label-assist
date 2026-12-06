"""Plain text from uploaded documents: TXT/Markdown, Word (.docx) and PDF.

Every function returns one text per file. Errors are ValueError with a message in Russian,
ready to show to the annotator.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from pypdf import PdfReader
from pypdf.errors import PdfReadError

DOCUMENT_TYPES = ("txt", "md", "docx", "pdf")
MAX_DOCX_XML_BYTES = 20 * 1024 * 1024  # Unpacked document.xml; guards against ZIP bombs.
MAX_PDF_PAGES = 300
_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_LINE_END = re.compile(r"[.!?…:;»\"”)\]]$")


def read_document(raw: bytes, filename: str) -> str:
    """Text of one TXT, MD, DOCX or PDF file with paragraphs separated by a blank line."""
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix in ("txt", "md"):
        text = _decode(raw, filename)
    elif suffix == "docx":
        text = _docx_text(raw, filename)
    elif suffix == "pdf":
        text = _pdf_text(raw, filename)
    elif suffix == "doc":
        raise ValueError(
            f"{filename}: старый формат Word (.doc) не поддерживается. "
            "Откройте файл в Word и сохраните как .docx."
        )
    else:
        raise ValueError(f"{filename}: поддерживаются файлы {', '.join(DOCUMENT_TYPES)}.")
    text = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n").replace("\r", "\n")).strip()
    if not text:
        raise ValueError(f"{filename}: файл пуст.")
    return text


def _decode(raw: bytes, filename: str) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"{filename}: файл должен быть в кодировке UTF-8. Сохраните его заново как UTF-8."
        ) from exc


def _docx_text(raw: bytes, filename: str) -> str:
    """Paragraphs of word/document.xml, including tables; no external library needed."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > MAX_DOCX_XML_BYTES:
                raise ValueError(f"{filename}: документ слишком большой для загрузки.")
            xml = archive.read(info)
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ValueError(f"{filename}: это не документ Word .docx или файл повреждён.") from exc
    if b"<!DOCTYPE" in xml[:2048].upper():
        raise ValueError(f"{filename}: документ содержит недопустимую разметку.")
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as exc:
        raise ValueError(f"{filename}: файл Word повреждён.") from exc
    paragraphs = []
    for paragraph in root.iter(f"{_WORD}p"):
        parts = []
        for node in paragraph.iter():
            if node.tag == f"{_WORD}t" and node.text:
                parts.append(node.text)
            elif node.tag == f"{_WORD}tab":
                parts.append("\t")
            elif node.tag in (f"{_WORD}br", f"{_WORD}cr"):
                parts.append("\n")
        line = "".join(parts).strip()
        if line:
            paragraphs.append(line)
    return "\n\n".join(paragraphs)


def _pdf_text(raw: bytes, filename: str) -> str:
    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError(f"{filename}: PDF защищён паролем. Снимите защиту и загрузите снова.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(f"{filename}: больше {MAX_PDF_PAGES} страниц — разделите документ.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except (PdfReadError, OSError, KeyError, TypeError) as exc:
        raise ValueError(f"{filename}: PDF повреждён или не читается.") from exc
    text = "\n\n".join(_join_lines(page) for page in pages if page.strip())
    if not text.strip():
        raise ValueError(
            f"{filename}: в PDF нет текстового слоя (похоже на скан). Распознайте текст (OCR) "
            "или загрузите исходный документ."
        )
    return text


def _join_lines(page: str) -> str:
    """Undo the visual line wrapping of a PDF page, keeping paragraph and sentence ends.

    Without this a name split over two lines («Анна» / «Белова») would not be found.
    """
    paragraphs = []
    for block in re.split(r"\n\s*\n", page):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        text = ""
        for line in lines:
            if not text:
                text = line
            elif text.endswith("-") and line[:1].islower():
                text = text[:-1] + line  # A word hyphenated at the end of a line.
            elif _LINE_END.search(text) and line[:1].isupper():
                text += "\n" + line
            else:
                text += " " + line
        if text:
            paragraphs.append(text)
    return "\n\n".join(paragraphs)
