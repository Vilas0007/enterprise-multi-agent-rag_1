"""Tests for text cleaning and text chunking."""

from backend.services.text_cleaner import clean_text
from backend.services.text_chunker import split_text


def test_clean_text_removes_extra_spaces():
    result = clean_text("Enterprise     RAG   Platform")

    assert result == "Enterprise RAG Platform"


def test_clean_text_removes_excessive_blank_lines():
    result = clean_text("First paragraph\n\n\n\nSecond paragraph")

    assert result == "First paragraph\n\nSecond paragraph"


def test_clean_text_removes_null_characters():
    result = clean_text("Enterprise\x00 RAG")

    assert result == "Enterprise RAG"


def test_clean_text_handles_empty_string():
    result = clean_text("")

    assert result == ""


def test_clean_text_normalizes_line_endings():
    result = clean_text("First line\r\nSecond line")

    assert result == "First line\nSecond line"


def test_split_text_creates_multiple_chunks():
    text = "abcdefghijklmnopqrstuvwxyz"

    chunks = split_text(
        text,
        chunk_size=10,
        chunk_overlap=2,
    )

    assert len(chunks) > 1

    # Every chunk must respect the character limit.
    for chunk in chunks:
        assert len(chunk) <= 10


def test_split_text_preserves_overlap():
    text = "abcdefghijklmnopqrstuvwxyz"

    chunks = split_text(
        text,
        chunk_size=10,
        chunk_overlap=2,
    )

    # Last two characters of the first chunk
    # should appear at the beginning of the next chunk.
    assert chunks[0][-2:] == chunks[1][:2]


def test_split_text_handles_empty_text():
    assert split_text("") == []


def test_split_text_rejects_invalid_chunk_size():
    try:
        split_text("hello world", chunk_size=0)
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_split_text_rejects_invalid_overlap():
    try:
        split_text("hello world", chunk_size=5, chunk_overlap=5)
        assert False, "Expected ValueError"
    except ValueError:
        pass
