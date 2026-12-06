"""Reading uploaded TXT, Word and PDF files into one plain text each."""

from __future__ import annotations

import io
import zipfile

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from annotator.documents import _join_lines, read_document

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def docx(body: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "word/document.xml", f"<w:document {W}><w:body>{body}</w:body></w:document>"
        )
    return buffer.getvalue()


def pdf(encrypt: bool = False) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    if encrypt:
        writer.encrypt("secret")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def text_pdf() -> bytes:
    writer = PdfWriter()
    for text in ("Alice joined Example Corp.", "A second paragraph."):
        page = writer.add_blank_page(width=200, height=200)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 10 180 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = stream
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("raw", "name", "start", "inside"),
    [
        ("Первый абзац.\n\nВторой абзац.".encode(), "text.txt", "Первый", "Второй"),
        (b"\xef\xbb\xbfFirst paragraph.\n\nSecond paragraph.", "text.md", "First", "Second"),
        (
            docx("<w:p><w:r><w:t>Первый</w:t></w:r></w:p><w:p><w:r><w:t>Второй</w:t></w:r></w:p>"),
            "text.docx",
            "Первый",
            "Второй",
        ),
        (text_pdf(), "text.pdf", "Alice", "second paragraph"),
    ],
)
def test_generated_documents_preserve_paragraphs(raw, name, start, inside) -> None:
    text = read_document(raw, name)
    assert text.startswith(start) and inside in text
    assert "\n\n" in text  # Paragraphs are kept.


def test_docx_keeps_paragraphs_tables_and_line_breaks() -> None:
    body = (
        "<w:p><w:r><w:t>Анна</w:t></w:r><w:r><w:t xml:space='preserve'> Белова</w:t></w:r></w:p>"
        "<w:p/>"
        "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Казань</w:t><w:br/><w:t>Омск</w:t></w:r></w:p>"
        "</w:tc></w:tr></w:tbl>"
    )
    assert read_document(docx(body), "a.docx") == "Анна Белова\n\nКазань\nОмск"


def test_pdf_lines_are_joined_without_splitting_names() -> None:
    page = "Анна\nБелова приехала в Ка-\nзань. Затем\nОна уехала.\n\nНовый абзац"
    assert _join_lines(page) == "Анна Белова приехала в Казань. Затем Она уехала.\n\nНовый абзац"


@pytest.mark.parametrize(
    ("raw", "name", "message"),
    [
        (pdf(), "scan.pdf", "нет текстового слоя"),
        (pdf(encrypt=True), "locked.pdf", "паролем"),
        (b"not a pdf", "broken.pdf", "повреждён"),
        (b"not a zip", "broken.docx", "не документ Word"),
        (docx("<w:p/>"), "empty.docx", "пуст"),
        (b"\xd0\xa2\xd0", "half.txt", "UTF-8"),
        (b"old", "old.doc", ".docx"),
        (b"x", "table.xlsx", "поддерживаются"),
    ],
)
def test_unreadable_files_get_a_clear_message(raw, name, message) -> None:
    with pytest.raises(ValueError, match=message):
        read_document(raw, name)
