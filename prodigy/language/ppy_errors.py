"""
---------------------
Syntax errors of .ppy
---------------------

:class:`PpySyntaxError` with line and column, and the explanation of Lark's errors (:func:`lark_error`): what was
expected, unclosed comments, the end of the program, constructs of the removed ``.pgcl`` syntax
(:func:`prodigy.language.syntax_errors.removed_construct`) and hints such as "assignments in .ppy are written
'x = e'".
"""
from __future__ import annotations

import re
from typing import Optional, Set, Tuple, Union

from lark import Token
from lark.exceptions import UnexpectedCharacters, UnexpectedEOF, UnexpectedInput, UnexpectedToken
from lark.tree import Meta

from prodigy.language.ppy_grammar import PARSER
from prodigy.language.syntax_errors import ProgramSyntaxError, position, removed_construct

_HINTS = {
    ":=": "assignments in .ppy are written 'x = e'",
    "//": "comments in .ppy start with '#'",
    "&": "use 'and' or '&&'",
    "^": "powers in .ppy are written 'x ** 2'",
    "?": "queries in .ppy are written 'query Pr[…]', 'query Ex[…]', 'query Var[…]' or 'query Cov[…, …]'",
}


class PpySyntaxError(ProgramSyntaxError):
    """A syntax error in a ``.ppy`` program, with line and column (1-based)."""


def syntax_error(where: Union[Meta, Token, None], message: str) -> PpySyntaxError:
    """A :class:`PpySyntaxError` at the position of a token or of a rule (``meta``), if it has one."""
    if where is None or getattr(where, "line", None) is None:
        return PpySyntaxError(message, None, None)
    return PpySyntaxError(message, where.line, where.column)


def _describe_terminal(name: str) -> str:
    try:
        pattern = PARSER.get_terminal(name).pattern
    except KeyError:
        return name
    if pattern.type == "str":
        return f"'{pattern.value}'"
    return {"NAME": "a name", "INT": "a number", "FLOAT": "a number",
            "INFINITY": "'∞'"}.get(name, name.lower())


def _describe_expected(name: str) -> str:
    if name == "$END":
        return "the end of the program"
    return _describe_terminal(name)


def _expected(names: Set[str]) -> str:
    described = sorted({_describe_expected(name) for name in names})
    if not described:
        return ""
    if len(described) > 8:
        return ", expected one of " + ", ".join(described[:8]) + ", …"
    return ", expected " + " or ".join(described)


_COMMENTS = re.compile(r"#[^\n]*|/\*[\s\S]*?\*/")


def _unterminated_comment(source: str) -> Optional[PpySyntaxError]:
    """A '/*' outside of comments that is never closed (the parse fails on it)."""
    start = _COMMENTS.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), source).find("/*")
    if start < 0:
        return None
    line = source.count("\n", 0, start) + 1
    return PpySyntaxError("The comment '/*' is never closed with '*/'.", line,
                          start - (source.rfind("\n", 0, start) + 1) + 1)


def lark_error(source: str, exc: UnexpectedInput) -> PpySyntaxError:
    """The error that Lark reports for ``source``, explained: what was expected, an unclosed comment, the end of
    the program, a construct of the removed ``.pgcl`` syntax, and hints for habits from other languages."""
    unterminated = _unterminated_comment(source)
    if unterminated is not None:
        return unterminated
    if isinstance(exc, UnexpectedToken) and exc.token.type == "$END":
        return PpySyntaxError("The program ends unexpectedly" + _expected(exc.expected) + ".",
                              *_end_position(source))
    if isinstance(exc, UnexpectedEOF):
        return PpySyntaxError("The program ends unexpectedly" + _expected(set(exc.expected)) + ".",
                              *_end_position(source))
    removed = _removed_construct(source, exc)
    if removed is not None:
        message, start = removed
        return PpySyntaxError(message + ".", *position(source, start))
    if isinstance(exc, UnexpectedToken):
        text = str(exc.token)
        message = f"Unexpected '{text}'" + _expected(exc.expected)
        start = exc.token.start_pos
        if text == "=" and start is not None and source[start - 1:start] == ":":
            text = ":="
    elif isinstance(exc, UnexpectedCharacters):
        offset = exc.pos_in_stream or 0
        text = source[offset:offset + 2]
        if text not in _HINTS:
            text = text[:1]
        message = f"Unexpected '{text}'" + _expected(set(exc.allowed or ()))
    else:
        text = ""
        message = str(exc)
    hint = _HINTS.get(text)
    if hint is not None:
        message += f" ({hint})"
    return PpySyntaxError(message + ".", exc.line, exc.column)


def _removed_construct(source: str, exc: UnexpectedInput) -> Optional[Tuple[str, int]]:
    if isinstance(exc, UnexpectedToken):
        return removed_construct(source, exc.token.start_pos, "INT" in exc.expected)
    if isinstance(exc, UnexpectedCharacters):
        return removed_construct(source, exc.pos_in_stream, "INT" in (exc.allowed or ()))
    return None


def _end_position(source: str) -> Tuple[int, int]:
    lines = source.split("\n")
    return len(lines), len(lines[-1]) + 1
