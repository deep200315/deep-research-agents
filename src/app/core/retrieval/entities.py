"""Regex entity extraction tuned to RBI and SEBI text.

Three kinds: circular and notification numbers, titles of acts, regulations and directions, and
domain acronyms. Keys are normalised so the same entity written two ways gets one key.
"""

import re
from enum import StrEnum

from app.schemas.corpus import Frozen


class EntityKind(StrEnum):
    REFERENCE = "reference"
    INSTRUMENT = "instrument"
    ACRONYM = "acronym"


class Entity(Frozen):
    key: str
    label: str
    kind: EntityKind


_DASHES = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"))

_REFERENCE = re.compile(
    r"""
    \bRBI/(?:[A-Z]+/)?\d{4}-\d{2,4}/\d+\b                    # RBI/2024-25/12, RBI/DOR/2021-22/86
    | \b(?:[A-Z][A-Za-z]{1,10}\.){1,6}(?:No\.\s?)?(?:[A-Z]+-)?
      \d+/[\d.-]+/\d{4}-\d{2}\b                               # DOR.CRE.REC.No.12/03.10.001/2024-25
    | \bSEBI/(?:[A-Za-z0-9-]+/)+\d{4}(?:-\d{2})?/\d+\b         # SEBI/HO/MRD/.../P/CIR/2024/123
    | \bCIR/(?:[A-Za-z0-9-]+/)+\d{4}\b                         # CIR/MRD/DP/123/2012
    """,
    re.VERBOSE,
)

# A capitalised word or a parenthesised group (one level of nesting), joined by spaces, dashes or
# small connector words, ending in an instrument word and a year.
_WORD = r"(?:[A-Z][A-Za-z'-]*|\((?:[^()]|\([^()]*\))*\))"
_JOIN = r"(?:\s+(?:(?:of|and|for|on|in|to|&)\s+)*|\s*-\s*)"
_INSTRUMENT = re.compile(
    rf"{_WORD}(?:{_JOIN}{_WORD}){{0,15}}\s+"
    r"(?i:Act|Code|Rules|Scheme|Regulations?|Directions?),?\s+\d{4}\b"
)

_ACRONYM = re.compile(r"\b([A-Z][A-Z0-9]{1,7}(?:-[A-Z]{2,6})?)s?\b")
# Three or more upper-case words in a row are a heading, not acronyms.
_CAPS_RUN = re.compile(r"\b[A-Z]{2,}(?:[ \t]+(?:-[ \t]+)?[A-Z]{2,}\b){2,}")
_ROMAN = re.compile(r"^(?=[IVX])X{0,3}(?:IX|IV|V?I{0,3})$")
# fmt: off
ACRONYM_STOPLIST = frozenset(
    {
        "AN", "AND", "ANNEX", "ANY", "ARE", "AS", "AT", "BANK", "BANKS", "BE", "BOARD", "BY",
        "CHIEF", "CIR", "CO", "DATE", "DATED", "DR", "FOR", "FORM", "FY", "GN", "GOI", "GOV", "HO",
        "ID", "IF", "IN", "INDIA", "INR", "IS", "IT", "LTD", "MASTER", "MR", "MRS", "MS", "NA",
        "NIL", "NO", "NOT", "NOTE", "OF", "ON", "OR", "PAGE", "PART", "PDF", "RBI", "RS", "SEBI",
        "SHRI", "SMT", "SR", "SUB", "THE", "TO", "URL", "WWW",
    }
)
# fmt: on


def normalise_key(text: str) -> str:
    """Casefold, one kind of dash with no spaces around it, no commas, single spaces."""
    text = re.sub(r"\s*-\s*", "-", text.translate(_DASHES).casefold())
    return " ".join(text.replace(",", " ").split())


def _reference_key(text: str) -> str:
    return re.sub(r"\s+", "", normalise_key(text))


def reference_keys(reference: str) -> list[str]:
    """Keys for a printed reference such as `DocumentRecord.reference` (it may hold several)."""
    found = [_reference_key(m.group()) for m in _REFERENCE.finditer(reference.translate(_DASHES))]
    return found or [_reference_key(reference)]


def extract_entities(text: str) -> list[Entity]:
    """Entities in `text`, one per key, references first, then instruments, then acronyms."""
    text = text.translate(_DASHES)
    found = [
        Entity(key=_reference_key(m.group()), label=m.group(), kind=EntityKind.REFERENCE)
        for m in _REFERENCE.finditer(text)
    ]
    rest = _REFERENCE.sub(" ", text)
    for m in _INSTRUMENT.finditer(rest):
        label = re.sub(r"^The\s+", "", " ".join(m.group().split()))
        found.append(Entity(key=normalise_key(label), label=label, kind=EntityKind.INSTRUMENT))
    for m in _ACRONYM.finditer(_CAPS_RUN.sub(" ", rest)):
        label = m.group(1)
        if label not in ACRONYM_STOPLIST and not _ROMAN.match(label):
            found.append(Entity(key=label.casefold(), label=label, kind=EntityKind.ACRONYM))
    unique: dict[str, Entity] = {}
    for e in found:
        unique.setdefault(e.key, e)
    return list(unique.values())
