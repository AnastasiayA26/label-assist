"""Reading uploaded TXT, Word and PDF files into one plain text each."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from pypdf import PdfWriter

from annotator.documents import _join_lines, read_document

FILES = Path(__file__).resolve().parents[1] / "data/examples/files"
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


@pytest.mark.parametrize(
    ("name", "start", "inside"),
    [
        ("news-ru.txt", "Хоккейный клуб", "Ирина Самойлова"),
        ("letter-ru.docx", "Уважаемая Светлана Игоревна!", "Фонд «Тихая полка»"),
        ("report-ru.pdf", "Городской совет Твери", "вагоностроительный завод «Тверской локомотив»"),
        ("science-en.pdf", "Small satellite maps", "Alfred Wegener Institute in Bremen"),
    ],
)
def test_sample_files_read_as_whole_sentences(name, start, inside) -> None:
    text = read_document((FILES / name).read_bytes(), name)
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
