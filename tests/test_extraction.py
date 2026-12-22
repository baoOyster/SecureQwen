"""AST extraction tests: valid functions, 3–200 line bounds, syntax errors -> UNK."""
from __future__ import annotations

import textwrap

from src.data.extract_functions import (
    MAX_LINES,
    MIN_LINES,
    extract_functions,
    extract_or_unk,
    parse_ok,
)
from src.data.labels import UNK


def _fn(n_lines: int, body: str = "return 0"):
    """Build a function spanning exactly n_lines (>=3)."""
    pad = "\n".join(f"    x{i} = {i}" for i in range(n_lines - 2))
    lines = ["def f():"] + pad.splitlines() + ["    " + body]
    return "\n".join(lines) + "\n"


def test_parses_valid_source():
    assert parse_ok("a = 1\n")
    assert parse_ok("def f():\n    return 2\n")


def test_syntax_error_not_parseable():
    assert not parse_ok("def f(:\n    pass\n")
    assert not parse_ok("if True\n")
    assert not parse_ok("def f(:\n    pass\n\nif True\n  x")  # compound errors
    assert parse_ok("")  # empty text is a valid (empty) module


def test_extract_simple_function():
    src = "def f(a):\n    b = a + 1\n    return b\n"
    funcs = extract_functions(src)
    assert len(funcs) == 1
    assert funcs[0].start_line == 1
    assert funcs[0].end_line == 3
    assert "return b" in funcs[0].code
    assert funcs[0].code_hash


def test_short_function_below_min_lines_excluded():
    src = "def f():\n    return 1\n"  # 2 lines
    assert extract_functions(src) == []


def test_boundary_min_lines_included():
    src = _fn(3)  # exactly 3 lines
    funcs = extract_functions(src)
    assert len(funcs) == 1


def test_boundary_max_lines_included():
    src = _fn(MAX_LINES)  # exactly 200 lines
    funcs = extract_functions(src)
    assert len(funcs) == 1


def test_over_max_lines_excluded():
    src = _fn(MAX_LINES + 1)
    assert extract_functions(src) == []


def test_syntax_error_returns_unk_record():
    bad = "def broken(:\n    pass\n"
    out = extract_or_unk(bad)
    assert len(out) == 1
    assert out[0].label == UNK
    assert out[0].code == bad


def test_multiple_functions_and_nested_defs():
    src = textwrap.dedent("""\
        def outer():
            a = 1

            def inner():
                b = 2
                return b

            return a
    """)
    funcs = extract_functions(src)
    names = sorted(f.code.splitlines()[0] for f in funcs)
    assert any("inner" in n for n in names)
    assert any("outer" in n for n in names)
    assert all(MIN_LINES <= (f.end_line - f.start_line + 1) <= MAX_LINES for f in funcs)


def test_duplicate_nested_snippets_deduped_within_file():
    src = textwrap.dedent("""\
        def a():
            x = 1
            return x

        def b():
            y = 1
            return y
    """)
    funcs = extract_functions(src)
    # identical bodies (different names differ, so 2 here) — hashes distinct
    hashes = {f.code_hash for f in funcs}
    assert len(hashes) == len(funcs)


def test_metadata_recorded():
    src = "def f():\n    a = 1\n    return a\n"
    (f,) = extract_functions(src, source="cp:shard-1", file_id="repoX/mdl.py")
    assert f.source == "cp:shard-1"
    assert f.file_id == "repoX/mdl.py"
    assert f.start_line == 1 and f.end_line == 3
    row = f.to_row()
    assert row["code_hash"] == f.code_hash and row["source"] == "cp:shard-1"
