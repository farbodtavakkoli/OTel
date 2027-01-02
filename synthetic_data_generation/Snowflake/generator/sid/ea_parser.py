"""Parse Enterprise Architect's PostgreSQL DDL export into plain records.

The export is regular (one statement kind per section), so a small lexer is
enough. Duplicates and broken statements are kept, not dropped, so later
stages can repair them and the report can account for every source object.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

_TOKEN = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<line_comment>--[^\n]*)
  | (?P<block_comment>/\*.*?\*/)
  | (?P<qident>"[^"]*")
  | (?P<string>'(?:[^']|'')*')
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<comma>,)
  | (?P<semi>;)
  | (?P<dot>\.)
  | (?P<word>[^\s(),;."']+)
    """,
    re.S | re.X,
)

_NULLABILITY = {"NULL", "NOT"}


@dataclass
class Column:
    name: str
    type: str
    nullable: bool | None
    default: str | None
    inline_comment: str | None


@dataclass
class TableDef:
    name: str
    columns: list[Column]
    ordinal: int  # position among CREATE TABLE statements


@dataclass
class PrimaryKey:
    table: str
    name: str
    columns: list[str]


@dataclass
class ForeignKey:
    table: str
    name: str
    columns: list[str]
    ref_table: str | None  # None when EA emitted an empty REFERENCES ()
    ref_columns: list[str]


@dataclass
class EAModel:
    tables: list[TableDef] = field(default_factory=list)
    primary_keys: list[PrimaryKey] = field(default_factory=list)
    foreign_keys: list[ForeignKey] = field(default_factory=list)
    table_comments: dict[str, str] = field(default_factory=dict)
    column_comments: dict[tuple[str, str], str] = field(default_factory=dict)
    drop_count: int = 0
    statement_count: int = 0
    unparsed: list[str] = field(default_factory=list)


@dataclass
class _Tok:
    kind: str
    text: str
    line: int


def _tokenize(text: str):
    """Yield statements as token lists; comments are kept with line numbers."""
    newlines = [i for i, ch in enumerate(text) if ch == "\n"]
    stmt: list[_Tok] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise ValueError(f"cannot tokenize at offset {pos}: {text[pos:pos + 40]!r}")
        kind = m.lastgroup
        pos = m.end()
        if kind in ("ws", "block_comment"):
            continue
        line = bisect.bisect_right(newlines, m.start())
        if kind == "semi":
            if any(t.kind != "line_comment" for t in stmt):
                yield stmt
            stmt = []
            continue
        stmt.append(_Tok(kind, m.group(), line))
    if any(t.kind != "line_comment" for t in stmt):
        yield stmt


def _ident(tok: _Tok) -> str:
    return tok.text[1:-1] if tok.kind == "qident" else tok.text


def _string(tok: _Tok) -> str:
    return tok.text[1:-1].replace("''", "'")


class _Cursor:
    def __init__(self, toks: list[_Tok]):
        self.toks = [t for t in toks if t.kind != "line_comment"]
        self.i = 0

    def peek(self, k: int = 0) -> _Tok | None:
        j = self.i + k
        return self.toks[j] if j < len(self.toks) else None

    def next(self) -> _Tok:
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def word(self, *expected: str) -> None:
        for exp in expected:
            tok = self.next()
            if tok.kind != "word" or tok.text.upper() != exp:
                raise ValueError(f"expected {exp}, got {tok.text!r}")

    def ident(self) -> str:
        tok = self.next()
        if tok.kind not in ("qident", "word"):
            raise ValueError(f"expected identifier, got {tok.text!r}")
        return _ident(tok)

    def ident_list(self) -> list[str]:
        """Read '( a, b )'; returns [] for '()'."""
        if self.next().kind != "lparen":
            raise ValueError("expected (")
        out = []
        while (tok := self.next()).kind != "rparen":
            if tok.kind in ("qident", "word"):
                out.append(_ident(tok))
        return out


def _parse_create(toks: list[_Tok], ordinal: int) -> TableDef:
    comments = {t.line: t.text[2:].strip() for t in toks if t.kind == "line_comment"}
    cur = _Cursor(toks)
    cur.word("CREATE", "TABLE")
    name = cur.ident()
    body = cur.toks[cur.i + 1:-1]  # inside the outer parentheses

    coldefs, part, depth = [], [], 0
    for tok in body:
        if tok.kind == "lparen":
            depth += 1
        elif tok.kind == "rparen":
            depth -= 1
        if tok.kind == "comma" and depth == 0:
            coldefs.append(part)
            part = []
        else:
            part.append(tok)
    if part:
        coldefs.append(part)

    columns = []
    for cd in coldefs:
        cname = _ident(cd[0])
        type_parts, nullable, default, i = [], None, None, 1
        while i < len(cd) and not (cd[i].kind == "word" and cd[i].text.upper() in _NULLABILITY | {"DEFAULT"}):
            type_parts.append(cd[i].text)
            i += 1
        while i < len(cd):
            word = cd[i].text.upper()
            if word == "NOT":
                nullable, i = False, i + 2
            elif word == "NULL":
                nullable, i = True, i + 1
            elif word == "DEFAULT":
                default = " ".join(t.text for t in cd[i + 1:])
                break
            else:
                raise ValueError(f"unexpected token {cd[i].text!r} in column {cname} of {name}")
        ctype = re.sub(r"\s*\(\s*", "(", " ".join(type_parts))
        ctype = re.sub(r"\s*\)", ")", ctype)
        columns.append(Column(cname, ctype, nullable, default, comments.get(cd[0].line)))
    return TableDef(name, columns, ordinal)


def _parse_alter(toks: list[_Tok], model: EAModel) -> None:
    cur = _Cursor(toks)
    cur.word("ALTER", "TABLE")
    table = cur.ident()
    cur.word("ADD", "CONSTRAINT")
    cname = cur.ident()
    kind = cur.next().text.upper()
    cur.word("KEY")
    cols = cur.ident_list()
    if kind == "PRIMARY":
        model.primary_keys.append(PrimaryKey(table, cname, cols))
        return
    if kind != "FOREIGN":
        raise ValueError(f"unsupported constraint kind {kind}")
    cur.word("REFERENCES")
    ref_table = None
    if cur.peek().kind in ("qident", "word"):
        ref_table = cur.ident()
    ref_cols = cur.ident_list()
    model.foreign_keys.append(ForeignKey(table, cname, cols, ref_table, ref_cols))


def _merge_text(existing: str | None, new: str) -> str:
    """Duplicate classes can carry two different definitions; keep both."""
    if not existing or new.strip() in existing:
        return new if not existing else existing
    if existing.strip() in new:
        return new
    return f"{existing}\n\n{new}"


def _parse_comment(toks: list[_Tok], model: EAModel) -> None:
    cur = _Cursor(toks)
    cur.word("COMMENT", "ON")
    target = cur.next().text.upper()
    if target == "TABLE":
        table = cur.ident()
        cur.word("IS")
        model.table_comments[table] = _merge_text(model.table_comments.get(table), _string(cur.next()))
    elif target == "COLUMN":
        table = cur.ident()
        if cur.next().kind != "dot":
            raise ValueError("expected . in COMMENT ON COLUMN")
        column = cur.ident()
        cur.word("IS")
        key = (table, column)
        model.column_comments[key] = _merge_text(model.column_comments.get(key), _string(cur.next()))
    else:
        raise ValueError(f"unsupported COMMENT target {target}")


def parse_ea_ddl(path: str) -> EAModel:
    with open(path, encoding="utf-8") as fh:
        text = fh.read().replace("\r\n", "\n")
    model = EAModel()
    creates = 0
    for toks in _tokenize(text):
        model.statement_count += 1
        head = " ".join(t.text.upper() for t in toks if t.kind == "word")[:30]
        try:
            if head.startswith("DROP TABLE"):
                model.drop_count += 1
            elif head.startswith("CREATE TABLE"):
                model.tables.append(_parse_create(toks, creates))
                creates += 1
            elif head.startswith("ALTER TABLE"):
                _parse_alter(toks, model)
            elif head.startswith("COMMENT ON"):
                _parse_comment(toks, model)
            else:
                raise ValueError("unknown statement")
        except (ValueError, IndexError) as exc:
            snippet = " ".join(t.text for t in toks)[:160]
            model.unparsed.append(f"{exc}: {snippet}")
    return model
