"""Split an AI answer into topics and statements and derive the chunk target size.

Structure first: headings, lead-ins ("Kosten: ...") and, when neither exists, blank lines.
If that yields a single topic and an embedding function is available, adjacent sentences
are compared and the answer is cut where their similarity drops.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from aam.models import SegmentedAnswer, Statement, Topic
from aam.text import count_words, normalize_space, short_label, split_sentences

MIN_TARGET = 15
MAX_TARGET = 80
MAX_HEADING_WORDS = 10
MAX_LEAD_WORDS = 5
MIN_STATEMENT_WORDS = 6  # a shorter sentence has no statement of its own and stays with its neighbour
# A sentence that opens with one of these refers to the sentence before it ("Das spendet Trost.") and is
# no statement on its own. The formal "Sie" / "Ihr" are left out on purpose: they open self-contained
# sentences; so are "So", "Auch" and "Hier", which open how-to sentences as often as references.
REFERENCE_OPENERS = frozenset(
    "es er ihm ihn dabei dadurch damit dafür davon dazu dort zudem außerdem daher deshalb darum dann denn "
    "trotzdem dennoch allerdings jedoch ebenso ebenfalls hierbei hierfür hierzu danach zuvor weiterhin "
    "zusätzlich stattdessen andernfalls sonst".split())
# "Das" and "Dies…" are pronouns only when a verb follows ("Das spendet Trost"); before a capitalised noun
# they are articles ("Das BAFA zahlt …", "Dieser Ratgeber zeigt …") and the sentence stands on its own.
DEMONSTRATIVE_OPENERS = frozenset("das dies diese dieser dieses diesen diesem".split())
MIN_FALLBACK_SENTENCES = 6
INTRO_LABEL = "Einleitung"
_SIMILARITY_EPS = 1e-6

Embed = Callable[[list[str]], Sequence[Optional[np.ndarray]]]

_BULLET = re.compile(r"^\s*(?:[-*•–·▪◦]|\d{1,2}[.)])\s+")
_MD_HEADING = re.compile(r"^\s*#{1,6}\s+")
_WHOLE_BOLD = re.compile(r"^\s*(\*\*|__)(.+?)\1\s*:?\s*$")
_LEAD_IN = re.compile(r"^(?P<label>[^:.!?]{1,80}):\s+(?P<rest>\S.*)$")
_LABEL_ONLY = re.compile(r"^(?P<label>[^:.!?]{1,80}):$")  # "Trockenlegung & Abdichtung:" before sub-items
_SENTENCE_END = re.compile(r"[.!:]$")  # a short question line ("Welche Leitungen werden durchgeführt?") is a heading
# Copied from Google's AI Mode / AI Overview, the text carries source chips: a name line ("SH-Netz-Shop",
# "syna.de", "YouTube" + "·Andreas Zink"), often followed by a "+3" line for further sources.
_PLUS_LINE = re.compile(r"^\s*\+\d+\s*$")
_AUTHOR_LINE = re.compile(r"^\s*·")
_DOMAIN_LINE = re.compile(r"^\s*[\w-]+(?:\.[\w-]+)*\.(?:de|com|org|net|at|ch|eu|info|io|tv|co|uk|fr|it|es|nl|dev|app)\s*$",
                          re.IGNORECASE)
_LEADING_SYMBOLS = re.compile("^[\\s\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]+")
_MAX_CHIP_WORDS = 6
# Copied as Markdown, the answer carries its sources as link footnotes: "[[1](https://…), [2](https://…)]".
_CITATION_GROUP = re.compile(r"\s*\[\s*\[\d+\]\([^)\s]*\)(?:\s*,\s*\[\d+\]\([^)\s]*\))*\s*\]")
_BARE_FOOTNOTE = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\](?!\()")
_MD_LINK = re.compile(r"\[([^\]\[]+)\]\((https?://[^)\s]+)\)")
_URL_IN_LINK = re.compile(r"\]\((https?://[^)\s]+)\)")
_VIDEO_POINTER = re.compile(r"^\s*(?:im folgenden video|in diesem video|in folgendem video|das folgende video|"
                            r"dieses video|im video unten|sieh dir (?:das|dieses) video)\b", re.IGNORECASE)
_VIDEO_HOSTS = ("youtube.com", "youtu.be", "vimeo.com", "tiktok.com")
# A bullet that opens with a short phrase and a full stop ("Flexibles Material. Das Gummi …") is a bold
# lead-in whose markup got lost in copying; it is read like "Flexibles Material: Das Gummi …".
_PERIOD_LEAD = re.compile(r"^(?P<label>[^.:!?\d]{4,60})\.\s+(?P<rest>\S.*)$")
# Video blocks copied along with the answer: platform name, duration, view count, age, "Weitere Videos".
_VIDEO_LINE = re.compile(
    r"^\s*(?:youtube|video|videos|weitere videos|mehr videos|videos ansehen|wiedergabe|"
    r"\d{1,2}:\d{2}(?::\d{2})?|[\d.,]+\s*(?:mio\.?|tsd\.?|k)?\s*aufrufe|"
    r"vor\s+\d+\s+(?:sekunden?|minuten?|stunden?|tag(?:en)?|wochen?|monat(?:en)?|jahr(?:en)?))\s*$",
    re.IGNORECASE)


@dataclass
class _Line:
    text: str
    bullet: bool
    forced_heading: bool  # markdown heading or a line that is bold as a whole
    after_blank: bool


@dataclass
class _Draft:
    label: str
    texts: list[str] = field(default_factory=list)
    forced: bool = False
    heading: bool = False  # opened by a heading line; lead-ins inside it are statements, not topics
    prefix: str = ""  # label of a "Label:" line, carried into the statements that follow it


def clean_pasted(text: str) -> tuple[str, list[str]]:
    """Drop source chips and video blocks from an answer copied out of Google's AI Mode / AI Overview and
    strip leading emoji from heading lines. Returns the cleaned text and the dropped lines."""
    text = _CITATION_GROUP.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = _BARE_FOOTNOTE.sub("", _MD_LINK.sub(r"\1", text))
    raw = text.split("\n")
    chips: set[str] = set()
    for i, line in enumerate(raw):
        if not _PLUS_LINE.match(line):
            continue
        j = i - 1
        while j >= 0 and (not raw[j].strip() or _AUTHOR_LINE.match(raw[j])):
            j -= 1
        if j >= 0:
            name = raw[j].strip()
            if 0 < count_words(name) <= _MAX_CHIP_WORDS and not _SENTENCE_END.search(name):
                chips.add(name)
    kept, dropped = [], []
    for line in raw:
        stripped = line.strip()
        if stripped and (_PLUS_LINE.match(line) or _AUTHOR_LINE.match(line) or _DOMAIN_LINE.match(line)
                         or _VIDEO_LINE.match(line) or _VIDEO_POINTER.match(line) or stripped in chips):
            dropped.append(stripped)
            continue
        kept.append(_LEADING_SYMBOLS.sub("", line) if stripped else line)
    return "\n".join(kept), dropped


_TRACKING = ("srsltid", "gclid", "fbclid", "msclkid")


def _without_tracking(url: str) -> str:
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if k.lower() not in _TRACKING and not k.lower().startswith("utm_")]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


def cited_urls(text: str) -> list[str]:
    """Source URLs an answer copied as Markdown carries in its links, in order of first appearance,
    without tracking parameters and without video platforms (a video has no main content to compare)."""
    from aam.ingest.urls import url_key

    seen: set[str] = set()
    out: list[str] = []
    for url in _URL_IN_LINK.findall(text or ""):
        url = _without_tracking(url)
        if any(host in url.lower() for host in _VIDEO_HOSTS):
            continue
        key = url_key(url)
        if key not in seen:
            seen.add(key)
            out.append(url)
    return out


def _parse_lines(text: str) -> list[_Line]:
    lines: list[_Line] = []
    blank = False
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not raw.strip():
            blank = True
            continue
        bullet = bool(_BULLET.match(raw))
        body = _BULLET.sub("", raw, count=1) if bullet else raw
        forced = bool(_MD_HEADING.match(body)) or bool(_WHOLE_BOLD.match(body))
        body = _MD_HEADING.sub("", body, count=1)
        body = normalize_space(body.replace("**", "").replace("__", ""))
        if not body:
            continue
        if bullet and not forced:
            period_lead = _PERIOD_LEAD.match(body)
            if period_lead and count_words(period_lead["label"]) <= MAX_LEAD_WORDS:
                body = f"{period_lead['label'].strip()}: {period_lead['rest'].strip()}"
        lines.append(_Line(body, bullet, forced, blank))
        blank = False
    return lines


def _heading_like(line: _Line) -> bool:
    """Short, unpunctuated, not a bullet and not a "Label: text" line (that is content, not a heading)."""
    return (not line.bullet and count_words(line.text) <= MAX_HEADING_WORDS
            and not _SENTENCE_END.search(line.text) and _lead_in(line) is None)


def _is_heading(line: _Line, following: Optional[_Line]) -> bool:
    """A heading needs text after it. Unless it is marked up explicitly, the next line must be
    running text (not itself heading-like), otherwise unpunctuated short lines become headings arbitrarily."""
    if following is None:
        return False
    if line.forced_heading:
        return True
    return _heading_like(line) and not _heading_like(following)


def _lead_in(line: _Line) -> Optional[re.Match]:
    match = _LEAD_IN.match(line.text)
    if match and count_words(match["label"]) <= MAX_LEAD_WORDS:
        return match
    return None


def _label_only(line: _Line) -> Optional[str]:
    match = _LABEL_ONLY.match(line.text)
    if match and count_words(match["label"]) <= MAX_LEAD_WORDS:
        return match["label"].strip()
    return None


def _structure_topics(lines: list[_Line]) -> list[_Draft]:
    following = [lines[i + 1] if i + 1 < len(lines) else None for i in range(len(lines))]
    explicit = any(_is_heading(line, following[i]) or _lead_in(line) for i, line in enumerate(lines))
    drafts: list[_Draft] = []
    for i, line in enumerate(lines):
        if _is_heading(line, following[i]):
            drafts.append(_Draft(line.text.rstrip(":").strip(), forced=line.forced_heading, heading=True))
            continue
        under_heading = bool(drafts) and drafts[-1].heading
        lead = _lead_in(line)
        if lead:
            if under_heading:  # "Sanierputz: Alter Putz wird ..." is a statement of the heading's topic
                drafts[-1].prefix = ""
                drafts[-1].texts.append(f"{lead['label'].strip()}: {lead['rest'].strip()}")
            else:
                drafts.append(_Draft(lead["label"].strip(), [lead["rest"].strip()]))
            continue
        label = _label_only(line)
        if label:
            if under_heading:  # "Trockenlegung & Abdichtung:" labels the sub-items that follow
                drafts[-1].prefix = label
            else:
                drafts.append(_Draft(label))
            continue
        if not drafts:
            drafts.append(_Draft(INTRO_LABEL))
        elif not explicit and line.after_blank and not line.bullet and drafts[-1].texts:
            drafts.append(_Draft(short_label(line.text)))
        text = line.text.rstrip(":").strip()
        drafts[-1].texts.append(f"{drafts[-1].prefix}: {text}" if drafts[-1].prefix else text)
    return _fold_empty(drafts)


def _fold_empty(drafts: list[_Draft]) -> list[_Draft]:
    """A heading without statements keeps its text: it becomes a statement of the topic before it."""
    out: list[_Draft] = []
    for draft in drafts:
        if draft.texts:
            out.append(draft)
        elif not draft.forced:
            if not out:
                out.append(_Draft(INTRO_LABEL))
            out[-1].texts.append(draft.label)
    return out


_FIRST_WORDS = re.compile(r"^[\W_]*([^\W\d_]+)\W+(\S+)?")


def _refers_back(sentence: str) -> bool:
    match = _FIRST_WORDS.match(sentence)
    if not match:
        return False
    first, second = match.group(1).lower(), match.group(2) or ""
    if first in REFERENCE_OPENERS:
        return True
    return first in DEMONSTRATIVE_OPENERS and bool(second) and second[0].islower()


def split_statement(text: str) -> list[str]:
    """A line with several sentences becomes several statements: the unit of a fact is the sentence.

    Two guards keep fragments from becoming statements of their own: a sentence that refers back to
    its predecessor (opens with a word from REFERENCE_OPENERS) or is shorter than MIN_STATEMENT_WORDS
    stays attached to the sentence before it (the first sentence attaches to the one after it).
    A lead-in label ("Die Fahrt: ...") is carried into every statement of the line.
    """
    label, body = "", text
    lead = _LEAD_IN.match(text)
    if lead and count_words(lead["label"]) <= MAX_LEAD_WORDS:
        label, body = lead["label"].strip(), lead["rest"].strip()
    sentences = split_sentences(body)
    if len(sentences) <= 1:
        return [text]
    groups: list[str] = []
    for sentence in sentences:
        if groups and (_refers_back(sentence) or count_words(sentence) < MIN_STATEMENT_WORDS):
            groups[-1] = f"{groups[-1]} {sentence}"
        else:
            groups.append(sentence)
    if len(groups) >= 2 and count_words(groups[0]) < MIN_STATEMENT_WORDS:
        groups[1] = f"{groups[0]} {groups[1]}"
        del groups[0]
    if len(groups) == 1:
        return [text]
    return [f"{label}: {group}" if label else group for group in groups]


def _split_long(texts: list[str]) -> list[str]:
    return [part for text in texts for part in split_statement(text)]


def _semantic_topics(sentences: list[str], embed: Embed) -> Optional[list[_Draft]]:
    vectors = embed(sentences)
    if any(v is None for v in vectors):
        return None
    matrix = np.vstack(vectors).astype(np.float32)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    similarities = np.sum(matrix[:-1] * matrix[1:], axis=1)
    if float(similarities.std()) < _SIMILARITY_EPS:
        return None  # similarities barely vary: no meaningful topic change, keep the structural result
    threshold = float(similarities.mean() - similarities.std())
    groups = [[sentences[0]]]
    for sentence, similarity in zip(sentences[1:], similarities):
        if similarity < threshold - _SIMILARITY_EPS:
            groups.append([sentence])
        else:
            groups[-1].append(sentence)
    if len(groups) < 2:
        return None
    return [_Draft(short_label(group[0]), group) for group in groups]


def derive_target(word_counts: list[int], content_factor: float = 1.0) -> tuple[int, float]:
    """Chunk target size and the raw median of the statement lengths.

    Website text carries more words per fact than a condensed AI statement (examples, transitions,
    reading flow), so the content chunks may be `content_factor` times the statement median. The
    result is clamped to MIN_TARGET..MAX_TARGET.
    """
    median = float(statistics.median(word_counts))
    return int(min(MAX_TARGET, max(MIN_TARGET, round(median * content_factor)))), median


def segment_answer(keyword: str, text: str, *, target_override: Optional[int] = None,
                   embed: Optional[Embed] = None, content_factor: float = 1.0) -> SegmentedAnswer:
    text, removed = clean_pasted(text)
    drafts = [_Draft(d.label, _split_long(d.texts)) for d in _structure_topics(_parse_lines(text))]
    if not drafts:
        raise ValueError("Die AI-Antwort enthält keine erkennbare Aussage.")
    method = "structure"
    if len(drafts) == 1 and embed is not None:
        sentences = [s for t in drafts[0].texts for s in split_sentences(t)]
        if len(sentences) >= MIN_FALLBACK_SENTENCES:
            semantic = _semantic_topics(sentences, embed)
            if semantic:
                drafts, method = semantic, "semantic"
    topics: list[Topic] = []
    next_id = 0
    for topic_id, draft in enumerate(drafts):
        statements = []
        for statement_text in draft.texts:
            statements.append(Statement(next_id, topic_id, statement_text, count_words(statement_text)))
            next_id += 1
        topics.append(Topic(topic_id, draft.label, tuple(statements)))
    derived, median = derive_target([s.words for t in topics for s in t.statements], content_factor)
    target = int(target_override) if target_override else derived
    return SegmentedAnswer(keyword.strip(), tuple(topics), target, median, method, content_factor, tuple(removed))
