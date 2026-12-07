"""Cut documents into chunks whose size follows the statements of the AI answer."""

from __future__ import annotations

import re

from typing import Sequence

import numpy as np

from aam.models import Chunk, ChunkStats, Document
from aam.sections import strip_heading_marker
from aam.text import count_words, normalize_space, split_sentences


def _windows(paragraph: str, target_words: int) -> list[str]:
    """Sentence windows of at most 2 x `target_words` words (a single longer sentence stays whole).

    Sentences are grouped greedily without overlap; every later window is preceded by the last
    sentence of the previous group when that still fits the limit.
    """
    return _window_units(split_sentences(paragraph), target_words)


def flow_windows(lines: Sequence[str], target_words: int) -> list[str]:
    """Windows over a whole page as running text. A line break counts as a sentence boundary:
    headings, list items and table cells carry no full stop, and joined into one text they would
    fuse into a single endless "sentence" that is never cut (measured on a shop export: 10 % of the
    text ended up in chunks above twice the target, the largest 313 words at a target of 18)."""
    units = [sentence for line in lines for sentence in split_sentences(line)]
    return _window_units(units, target_words)


def _window_units(units: Sequence[str], target_words: int) -> list[str]:
    limit = 2 * target_words
    groups: list[list[str]] = []
    current: list[str] = []
    current_words = 0
    for sentence in units:
        words = count_words(sentence)
        if current and current_words + words > limit:
            groups.append(current)
            current, current_words = [], 0
        current.append(sentence)
        current_words += words
        if current_words >= target_words:
            groups.append(current)
            current, current_words = [], 0
    if current:
        groups.append(current)

    def size(group: list[str]) -> int:
        return sum(count_words(s) for s in group)

    if len(groups) >= 2 and size(groups[-1]) < target_words / 2 and size(groups[-2]) + size(groups[-1]) <= limit:
        last = groups.pop()
        groups[-1] = groups[-1] + last

    windows: list[str] = []
    for i, group in enumerate(groups):
        overlap = groups[i - 1][-1] if i else None
        if overlap is not None and count_words(overlap) + size(group) <= limit:
            group = [overlap, *group]
        windows.append(" ".join(group))
    return windows


MAX_SPLIT_EXAMPLES = 20


_LIST_MARKER = re.compile(r"^(?:[-*•–·▪◦]|\d{1,2}[.)])\s+")


def _plain_line(line: str) -> str:
    """One line of main content without heading or list markers (pasted text may carry them)."""
    return normalize_space(_LIST_MARKER.sub("", strip_heading_marker(line.strip()), count=1))


def _window_document(doc: Document, target_words: int) -> list[Chunk]:
    """Layout ignored: the page as one running text, cut into windows of target size that may cross
    paragraphs (the same windows the topic comparison uses). Line breaks still end a sentence."""
    lines = [plain for plain in (_plain_line(line) for line in doc.text.split("\n")) if plain]
    windows = flow_windows(lines, target_words)
    return [Chunk(doc.url, doc.origin, i, text, count_words(text)) for i, text in enumerate(windows)]


def _chunk_document(doc: Document, target_words: int, *, merge_short: bool, split_long: bool,
                    ignore_layout: bool = False) -> tuple[list[Chunk], int, int, list[tuple[str, int, int, str]]]:
    if ignore_layout:
        return _window_document(doc, target_words), 0, 0, []
    limit = 2 * target_words
    half = target_words / 2
    pieces: list[tuple[str, bool]] = []  # (text, is a continuation window of a split paragraph)
    split = 0
    examples: list[tuple[str, int, int, str]] = []
    for line in doc.text.split("\n"):
        paragraph = _plain_line(line)
        if not paragraph:
            continue
        words = count_words(paragraph)
        if split_long and words > limit:
            windows = _windows(paragraph, target_words)
            if len(windows) > 1:
                split += 1
                preview = " ".join(paragraph.split()[:10]) + " …"
                examples.append((doc.url, words, len(windows), preview))
            pieces.extend((w, i > 0) for i, w in enumerate(windows))
        else:
            pieces.append((paragraph, False))

    texts: list[str] = []
    continuation: list[bool] = []  # flag of the first piece of each text
    merged = 0
    for piece, is_continuation in pieces:
        if (merge_short and texts and not is_continuation and count_words(texts[-1]) < half
                and count_words(texts[-1]) + count_words(piece) <= limit):
            texts[-1] = f"{texts[-1]} {piece}"
            merged += 1
        else:
            texts.append(piece)
            continuation.append(is_continuation)
    if (merge_short and len(texts) >= 2 and not continuation[-1] and count_words(texts[-1]) < half
            and count_words(texts[-2]) + count_words(texts[-1]) <= limit):
        tail = texts.pop()
        texts[-1] = f"{texts[-1]} {tail}"
        merged += 1

    chunks = [Chunk(doc.url, doc.origin, i, text, count_words(text)) for i, text in enumerate(texts)]
    return chunks, merged, split, examples


def chunk_document(doc: Document, target_words: int, *, merge_short: bool = True,
                   split_long: bool = True, ignore_layout: bool = False) -> tuple[list[Chunk], int, int]:
    """Return (chunks, merged paragraphs, split paragraphs) for one document.

    `merge_short` joins paragraphs below half the target with their neighbour; `split_long` cuts
    paragraphs above twice the target into sentence windows. Both can be switched off, then the
    paragraphs of the page are used as they are. `ignore_layout` drops the paragraph structure
    altogether and lays fixed sentence windows over the running text.
    """
    chunks, merged, split, _ = _chunk_document(doc, target_words, merge_short=merge_short, split_long=split_long,
                                               ignore_layout=ignore_layout)
    return chunks, merged, split


def stats_for(chunks: Sequence[Chunk], *, documents: int, merged: int = 0, split: int = 0,
              empty_urls: Sequence[str] = (), split_examples: Sequence[tuple[str, int, int, str]] = (),
              merge_short: bool = True, split_long: bool = True, ignore_layout: bool = False) -> ChunkStats:
    words = [c.words for c in chunks]
    if not words:
        return ChunkStats(documents, 0, 0.0, 0.0, 0.0, merged, split, tuple(empty_urls),
                          tuple(split_examples), merge_short, split_long, ignore_layout)
    p10, median, p90 = (float(v) for v in np.percentile(words, [10, 50, 90]))
    return ChunkStats(documents, len(words), median, p10, p90, merged, split, tuple(empty_urls),
                      tuple(split_examples), merge_short, split_long, ignore_layout)


def chunk_documents(docs: Sequence[Document], target_words: int, *, merge_short: bool = True,
                    split_long: bool = True, ignore_layout: bool = False) -> tuple[list[Chunk], ChunkStats]:
    chunks: list[Chunk] = []
    merged = split = 0
    empty: list[str] = []
    examples: list[tuple[str, int, int, str]] = []
    for doc in docs:
        doc_chunks, doc_merged, doc_split, doc_examples = _chunk_document(
            doc, target_words, merge_short=merge_short, split_long=split_long, ignore_layout=ignore_layout)
        if not doc_chunks:
            empty.append(doc.url)
        chunks.extend(doc_chunks)
        merged += doc_merged
        split += doc_split
        examples.extend(doc_examples)
    return chunks, stats_for(chunks, documents=len(docs), merged=merged, split=split, empty_urls=empty,
                             split_examples=examples[:MAX_SPLIT_EXAMPLES], merge_short=merge_short,
                             split_long=split_long, ignore_layout=ignore_layout)
