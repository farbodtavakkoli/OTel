"""Turn EA's mangled identifiers into readable, unquoted UPPER_SNAKE_CASE.

EA flattened class and attribute names ('AbsoluteCalendarAlarm' became
'Absolutecalendaralarm'), but kept the original casing inside FK constraint
names, association names and role-named columns. We recover what we can from
those and split the rest into words with a vocabulary learned from the same
identifiers, backed by the system dictionary.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter

# Snowflake reserved & limited keywords (docs: sql-reference/reserved-keywords).
# ACCOUNT, CONNECTION, DATABASE, GSCLUSTER, ISSUE, ORGANIZATION, SCHEMA and VIEW
# are only limited in SHOW commands and compile fine as names, so they are allowed.
RESERVED = set("""
ALL ALTER AND ANY AS BETWEEN BY CASE CAST CHECK COLUMN CONNECT CONSTRAINT CREATE
CROSS CURRENT CURRENT_DATE CURRENT_TIME CURRENT_TIMESTAMP CURRENT_USER DELETE
DISTINCT DROP ELSE EXISTS FALSE FOLLOWING FOR FROM FULL GRANT GROUP HAVING ILIKE
IN INCREMENT INNER INSERT INTERSECT INTO IS JOIN LATERAL LEFT LIKE LOCALTIME
LOCALTIMESTAMP MINUS NATURAL NOT NULL OF ON OR ORDER QUALIFY REGEXP REVOKE RIGHT
RLIKE ROW ROWS SAMPLE SELECT SET SOME START TABLE TABLESAMPLE THEN TO TRIGGER
TRUE TRY_CAST UNION UNIQUE UPDATE USING VALUES WHEN WHENEVER WHERE WINDOW WITH
""".split())

_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_SHORT_WORDS = {"id", "of", "to", "by", "in", "on", "is", "as", "or", "at", "up", "ip", "os",
                "pm", "bp", "no", "an", "be", "do", "if", "it", "my", "we", "ci", "ui"}


def camel_words(name: str) -> list[str]:
    # 'aPISpecification', 'sCRUM', 'iPDRSPData': EA lower-cased the first letter of an acronym
    if re.match(r"[a-z][A-Z]{2,}", name):
        name = name[0].upper() + name[1:]
    return _CAMEL.findall(name)


class Segmenter:
    """Viterbi word segmentation over a model-derived vocabulary."""

    _SUFFIXES = ("ies", "es", "s", "ed", "d", "ing", "er", "ers", "ment", "ments")

    def __init__(self, model_words: Counter, dictionary_path: str = "/usr/share/dict/words"):
        self.dictionary: set[str] = set()
        if os.path.exists(dictionary_path):
            with open(dictionary_path, encoding="utf-8", errors="ignore") as fh:
                self.dictionary = {w.strip() for w in fh if w[:1].islower() and len(w.strip()) > 3}
        # Long tokens are usually flattened concatenations that leaked in; keep
        # them only when they are real dictionary words.
        self.model = Counter({
            w: c for w, c in model_words.items()
            if (len(w) > 2 or w in _SHORT_WORDS) and (len(w) <= 12 or w in self.dictionary)
        })
        self.total = sum(self.model.values()) or 1
        self.max_len = 30
        self._cache: dict[str, list[str]] = {}

    def _known_cost(self, word: str) -> float | None:
        count = self.model.get(word)
        if count:
            return -math.log(count / self.total)
        if word in self.dictionary:
            return -math.log(0.5 / self.total) + 4.0
        return None

    def _word_cost(self, word: str) -> float | None:
        """Cost of a known word, including simple inflections; None if unknown."""
        if word.isdigit():
            return 1.0
        cost = self._known_cost(word)
        if cost is not None:
            return cost
        for suffix in self._SUFFIXES:  # slots, reporting, enabled, decrements
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                stem = word[: -len(suffix)]
                for candidate in (stem, stem + "e", stem + "y"):
                    cost = self._known_cost(candidate)
                    if cost is not None:
                        return cost + 1.5
        return None

    def _cost(self, word: str) -> float:
        cost = self._word_cost(word)
        # Unknown text is allowed but expensive, growing slowly with length so a
        # typo such as 'pattterns' stays whole instead of shattering.
        return cost if cost is not None else 14.0 + 4.0 * len(word)

    def split(self, text: str) -> list[str]:
        """Split a lower-case run such as 'customerrank' into ['customer', 'rank']."""
        text = text.lower()
        if text in self._cache:
            return self._cache[text]
        n = len(text)
        best = [0.0] + [math.inf] * n
        back = [0] * (n + 1)
        for end in range(1, n + 1):
            for start in range(max(0, end - self.max_len), end):
                cost = best[start] + self._cost(text[start:end])
                if cost < best[end]:
                    best[end], back[end] = cost, start
        words, end = [], n
        while end > 0:
            words.append(text[back[end]:end])
            end = back[end]
        words.reverse()
        self._cache[text] = words
        return words


def build_vocabulary(identifiers: list[str], prose: list[str]) -> Counter:
    """Word counts from case-bearing identifiers plus the SID definitions text."""
    vocab: Counter = Counter()
    for ident in identifiers:
        for part in re.split(r"[^A-Za-z0-9]+", ident):
            words = camel_words(part)
            if len(words) > 1:  # only identifiers that still carry case boundaries
                vocab.update(w.lower() for w in words if not w.isdigit())
    for text in prose:
        # Definitions mention attributes in camelCase ('audibleAlarm'); split those
        # before lower-casing so they don't become fake compound words.
        for token in re.findall(r"[A-Za-z]{3,}", text):
            vocab.update(w.lower() for w in camel_words(token) if len(w) >= 3)
    # Drop compounds such as 'costrate' or 'partyrole' that leaked in from
    # inconsistently cased identifiers when both halves are far more common.
    for word, count in list(vocab.items()):
        for i in range(3, len(word) - 2):
            left, right = word[:i], word[i:]
            if vocab.get(left, 0) >= 5 * count and vocab.get(right, 0) >= 5 * count:
                del vocab[word]
                break
    return vocab


class Namer:
    def __init__(self, segmenter: Segmenter, recovered: dict[str, str]):
        self.seg = segmenter
        self.recovered = recovered  # EA table name -> original CamelCase

    def words(self, name: str) -> list[str]:
        """Words of an EA identifier, recovering case boundaries where possible."""
        name = self.recovered.get(name, name)
        out: list[str] = []
        for part in re.split(r"[^A-Za-z0-9]+", name):
            if not part:
                continue
            for w in camel_words(part):
                if w.isdigit() or w.isupper():
                    out.append(w.lower())
                else:
                    out.extend(self.seg.split(w))
        return out

    @staticmethod
    def join(words: list[str]) -> str:
        parts: list[str] = []
        for w in words:
            if w.isdigit() and parts:
                parts[-1] += w  # ACCOUNT2, not ACCOUNT_2
            else:
                parts.append(w)
        ident = "_".join(parts).upper()
        if ident[:1].isdigit():
            ident = "N_" + ident
        return ident

    def snake(self, name: str) -> str:
        return self.join(self.words(name))


def recover_camel_case(tables: set[str], fks) -> dict[str, str]:
    """EA keeps the original class casing inside FK names: FK_<Child>_<Parent|role>."""
    recovered: dict[str, str] = {}
    for fk in fks:
        if not fk.name.startswith("FK_"):
            continue
        body = fk.name[3:]
        child = body[:len(fk.table)]
        if child.lower() == fk.table.lower() and child != fk.table:
            recovered.setdefault(fk.table, child)
        tail = body[len(fk.table) + 1:]
        if fk.ref_table and tail.lower() == fk.ref_table.lower() and tail != fk.ref_table:
            recovered.setdefault(fk.ref_table, tail)
    return {k: v for k, v in recovered.items() if k in tables}
