"""Chunks: about 750-1500 characters, cut at paragraph or sentence ends, exact, no overlap."""

import itertools
import re

import pytest

from app.core.corpus.chunk import MAX_CHARS, chunk_text

pytestmark = pytest.mark.unit


def sentence(i: int) -> str:
    return f"Clause {i} requires regulated entities to report the matter within {i % 30} days."


def document() -> str:
    paragraphs = [
        "CHAPTER I PRELIMINARY",
        " ".join(sentence(i) for i in range(70)),  # one paragraph of about 5,000 characters
        *(sentence(i) for i in range(70, 110)),  # many short paragraphs
        "Annex",
        "x" * 4000,  # one "word" with no boundary at all
        "Yours faithfully",
    ]
    return "\n".join(paragraphs)


def test_offsets_ids_sizes_and_no_overlap() -> None:
    text = document()
    chunks = chunk_text("rbi-md-kyc-2016", text)

    assert len(chunks) > 5
    previous_end = 0
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_id == f"rbi-md-kyc-2016#{i:04d}"
        assert (chunk.doc_id, chunk.ord) == ("rbi-md-kyc-2016", i)
        assert chunk.text == text[chunk.start : chunk.end]
        assert chunk.text == chunk.text.strip()
        assert chunk.start >= previous_end
        assert len(chunk.text) <= MAX_CHARS
        previous_end = chunk.end
    assert all(len(c.text) >= MAX_CHARS // 2 - 1 for c in chunks[:-1])
    # Nothing is lost: only whitespace lies between chunks.
    gaps = [text[a.end : b.start] for a, b in itertools.pairwise(chunks)]
    assert all(not gap.strip() for gap in [text[: chunks[0].start], *gaps, text[chunks[-1].end :]])


def test_cuts_fall_on_paragraph_then_sentence_boundaries() -> None:
    text = document()
    for chunk in chunk_text("doc", text):
        if "x" * 100 in chunk.text:
            continue  # the boundary-less word can only be cut where it must be
        after = text[chunk.end : chunk.end + 1]
        assert after in ("", "\n", " ")
        assert after != " " or re.search(r"[.!?;:]$", chunk.text)


def test_paragraphs_are_packed_up_to_the_maximum() -> None:
    paragraphs = ["a" * 599 + ".", "b" * 599 + ".", "c" * 599 + "."]
    chunks = chunk_text("doc", "\n".join(paragraphs))
    assert [c.text for c in chunks] == ["\n".join(paragraphs[:2]), paragraphs[2]]


def test_empty_text_has_no_chunks() -> None:
    assert chunk_text("doc", "") == []
    assert chunk_text("doc", " \n \n") == []
