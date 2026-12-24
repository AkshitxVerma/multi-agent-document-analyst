"""Small text helpers shared by the offline (fake) backends."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the and or but if of to in on at for from by with without about into over under is are was were be
    been being do does did done have has had having i me my we our you your he she it its they them their this that
    these those what which who whom whose when where why how can could should would will shall may might must
    not no yes any all each per than then there here as so such also only just very more most less much many
    please tell explain describe give get need does someone employee employees company us""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def _stem(t: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def content_terms(text: str) -> set[str]:
    return {_stem(t) for t in tokens(text)}


def sentences(text: str) -> list[str]:
    out = []
    for s in _SENT_SPLIT.split(text):
        s = s.strip().lstrip("#-*> ").strip()
        if len(s) >= 20:
            out.append(s)
    return out


def overlap(a: set[str], b: set[str]) -> float:
    """Fraction of `a` covered by `b`."""
    return len(a & b) / len(a) if a else 0.0


def f1(pred: str, ref: str) -> float:
    p, r = content_terms(pred), content_terms(ref)
    common = len(p & r)
    if not p or not r or common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def strip_citations(text: str) -> str:
    return re.sub(r"\[\d+\]", "", text)
