"""scispaCy drug-mention detector: fallback when the LLM is unavailable, and
cross-check signal for extraction confidence (README §2.1)."""

from __future__ import annotations

from functools import lru_cache

import spacy

from athena.config import load_config
from athena.extraction.align import Span


@lru_cache(maxsize=1)
def _nlp():
    # Only the NER component is needed.
    return spacy.load(load_config()["extraction"]["scispacy_model"], disable=["parser", "lemmatizer"])


_MAX_CHUNK = 90_000


def chemical_spans(text: str) -> list[Span]:
    nlp = _nlp()
    if len(text) <= _MAX_CHUNK:
        return [Span(e.start_char, e.end_char, e.text) for e in nlp(text).ents if e.label_ == "CHEMICAL"]
    out: list[Span] = []
    pos = 0
    while pos < len(text):
        end = min(pos + _MAX_CHUNK, len(text))
        if end < len(text):
            nl = text.rfind("\n", pos, end)
            if nl > pos:
                end = nl + 1
        doc = nlp(text[pos:end])
        out.extend(Span(pos + e.start_char, pos + e.end_char, e.text) for e in doc.ents if e.label_ == "CHEMICAL")
        pos = end
    return out
