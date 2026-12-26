"""AST extraction of Python function snippets (3-200 lines; syntax -> UNK)."""
from __future__ import annotations

import ast
from dataclasses import dataclass

from ..common import sha256_text

MIN_LINES = 3
MAX_LINES = 200


def parse_ok(code: str) -> bool:
    """True when code parses as a Python module (empty file is valid)."""
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


@dataclass
class FunctionSnippet:
    code: str
    start_line: int
    end_line: int
    code_hash: str
    source: str | None = None
    file_id: str | None = None
    label: str | None = None

    def to_row(self) -> dict:
        return {
            "code": self.code,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "code_hash": self.code_hash,
            "source": self.source,
            "file_id": self.file_id,
            "label": self.label,
        }


def _snippet(code: str, start: int, end: int, source: str | None,
             file_id: str | None, label: str | None = None) -> FunctionSnippet:
    return FunctionSnippet(
        code=code,
        start_line=start,
        end_line=end,
        code_hash=sha256_text(code),
        source=source,
        file_id=file_id,
        label=label,
    )


def extract_functions(code: str, source: str | None = None,
                      file_id: str | None = None) -> list[FunctionSnippet]:
    """Extract FunctionDef/AsyncFunctionDef nodes within [MIN_LINES, MAX_LINES]."""
    if not parse_ok(code):
        return []
    tree = ast.parse(code)
    lines = code.splitlines()
    nodes = [
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and getattr(n, "end_lineno", None) is not None
    ]
    nodes.sort(key=lambda n: (n.lineno, n.col_offset))
    out: list[FunctionSnippet] = []
    for node in nodes:
        start = node.lineno
        end = node.end_lineno
        n_lines = end - start + 1
        if n_lines < MIN_LINES or n_lines > MAX_LINES:
            continue
        snippet = "\n".join(lines[start - 1:end])
        out.append(_snippet(snippet, start, end, source, file_id))
    return out


def extract_or_unk(code: str, source: str | None = None,
                   file_id: str | None = None,
                   label: str | None = None) -> list[FunctionSnippet]:
    """Parseable code -> function snippets; unparseable code -> one UNK row."""
    from .labels import UNK

    if not parse_ok(code):
        lines = code.splitlines()
        end = max(len(lines), 1)
        return [_snippet(code, 1, end, source, file_id, label=UNK)]
    snippets = extract_functions(code, source=source, file_id=file_id)
    if label is not None:
        for s in snippets:
            s.label = label
    return snippets
