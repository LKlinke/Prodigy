"""
Short forms of names for typing on the command line (``docs/source/design-measure.md``, decisions 31 and 32).

The rule: the short form of a name of several words (separated by ``-``, or ``_``) is the first letter of each word,
in order; a name of one word is its own short form. If two names would get the same short form, the first word in
which they differ contributes, in both, the shortest prefix that tells them apart, at least three letters
(:func:`short_form_by_rule`). Exceptions replace the rule's form where it is hard to remember or misleading, or not
shorter than the name; they are listed by hand where the names are registered.

A :class:`ShortForms` holds the names of one namespace (the loop strategies and exploration modes; the CLI commands
are single words and have none, decision 34) with their short forms. It refuses a name or short form that equals
another name or short form of the namespace, and resolves typed text exactly: first as a long name, then as a short
form. A short form, once official, never changes: a name added later whose short form would clash takes the longer
form of the rule itself.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Mapping, Optional

__all__ = ["ShortForms", "short_form_by_rule", "words"]

_MIN_PREFIX = 3
"""The shortest prefix that a differing word contributes to tell two names apart."""


def words(name: str) -> List[str]:
    """The words of ``name``, separated by ``_`` or ``-`` (empty words are dropped)."""
    return [word for word in re.split(r"[_-]", name) if word]


def _acronym(parts: List[str]) -> str:
    return "".join(word[0] for word in parts) if len(parts) > 1 else "".join(parts)


def _apart(name: str, other: str) -> Optional[str]:
    """The short form of ``name`` that tells it apart from ``other``, whose first letters are the same: the first
    word in which they differ contributes the shortest prefix that tells the two words apart, at least
    :data:`_MIN_PREFIX` letters. ``None`` if no such word exists (the names have the same words)."""
    mine, theirs = words(name), words(other)
    for index, (word, their_word) in enumerate(zip(mine, theirs)):
        if word == their_word:
            continue
        length = next((i + 1 for i, (a, b) in enumerate(zip(word, their_word)) if a != b),
                      min(len(word), len(their_word)) + 1)
        prefix = word[:max(length, _MIN_PREFIX)]
        return "".join(w[0] for w in mine[:index]) + prefix + "".join(w[0] for w in mine[index + 1:])
    return None


def short_form_by_rule(name: str, others: Iterable[str] = ()) -> str:
    """The short form of ``name`` by the rule of decision 32, among the names ``others`` of its namespace (``name``
    itself may be among them): the first letters of its words, unless another name of as many words has the same
    first letters; then the first differing word contributes its shortest distinguishing prefix (in both names)."""
    parts = words(name)
    base = _acronym(parts)
    if len(parts) < 2:
        return base
    for other in others:
        if other != name and len(words(other)) == len(parts) and _acronym(words(other)) == base:
            apart = _apart(name, other)
            if apart is not None:
                return apart
    return base


class ShortForms:
    """The long names of one namespace and their short forms.

    :param kind: what the names are (``"loop strategy"``), for the messages.
    :param exceptions: the listed exceptions of decision 32, long name -> short form; they replace the rule's form.
    """

    def __init__(self, kind: str, exceptions: Mapping[str, str]):
        self.kind = kind
        self.exceptions: Dict[str, str] = dict(exceptions)
        self._short: Dict[str, str] = {}  # long name -> short form, in the order of registration

    def derive(self, name: str) -> str:
        """The short form ``name`` gets when it is added now: its listed exception, or the rule's form; if that
        equals the short form of a registered name of as many words, the longer form of the rule that tells the two
        apart (the registered name keeps its form)."""
        if name in self.exceptions:
            return self.exceptions[name]
        base = short_form_by_rule(name)
        for other, short in self._short.items():
            if other != name and short == base and len(words(other)) == len(words(name)) > 1:
                return _apart(name, other) or base
        return base

    def check(self, name: str) -> str:
        """The short form of ``name`` (:meth:`derive`) after checking that neither the name nor the short form
        equals another registered name or short form; raises :class:`ValueError` naming the clash."""
        short = self.derive(name)
        for other, other_short in self._short.items():
            if other == name:
                continue
            for mine in dict.fromkeys((name, short)):
                if mine in (other, other_short):
                    what = "name" if mine == other else "short form"
                    raise ValueError(
                        f"The {self.kind} {name!r} (short form {short!r}) clashes with the {what} {mine!r} of the "
                        f"{self.kind} {other!r}")
        return short

    def add(self, name: str) -> str:
        """Registers ``name`` with its short form (:meth:`check`) and returns the short form."""
        short = self.check(name)
        self._short[name] = short
        return short

    def short_form(self, name: str) -> str:
        """The short form of the registered name ``name``."""
        return self._short[name]

    def items(self) -> Dict[str, str]:
        """The registered long names with their short forms."""
        return dict(self._short)

    def resolve(self, text: str) -> Optional[str]:
        """The long name that ``text`` names: ``text`` itself if it is a registered name, otherwise the name whose
        short form it is (matched exactly), otherwise ``None``."""
        if text in self._short:
            return text
        return next((name for name, short in self._short.items() if short == text), None)
