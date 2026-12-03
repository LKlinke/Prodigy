"""
When two example files contain the same program: the normal form of the catalog test (``docs/source/examples.md``).

A program is parsed and printed with the ``.ppy`` printer, so comments and layout do not count. Its variables,
parameters and constants are then renamed ``v0``, ``v1``, … in the order of their first use in the instructions
(declarations sorted after renaming), so two programs that differ only in their names have the same normal form.

This decides syntactic identity up to renaming, not semantic equality: ``x = 0`` and ``x = x - 1`` under the guard
``x == 1`` have different forms. The inventory of #561 found such pairs by hand.
"""
from __future__ import annotations

import re
from typing import Dict, List

from prodigy.language import parse_program
from prodigy.language.ppy_printer import instr_to_ppy, node_to_ppy

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def normal_form(source: str) -> str:
    """The program of ``source`` printed with its names replaced by ``v0``, ``v1``, …"""
    program = parse_program(source)
    names = {str(v) for v in program.variables} | {str(v) for v in program.parameters} | \
        {str(v) for v in program.constants}
    instructions = "\n".join(instr_to_ppy(instr) for instr in program.instructions)
    declarations: List[str] = [node_to_ppy(decl) for decl in program.declarations]
    order: Dict[str, str] = {}
    for match in _IDENTIFIER.finditer(instructions + "\n" + "\n".join(declarations)):
        name = match.group(0)
        if name in names and name not in order:
            order[name] = f"v{len(order)}"

    def rename(text: str) -> str:
        return _IDENTIFIER.sub(lambda m: order.get(m.group(0), m.group(0)), text)

    return "\n".join(sorted(rename(d) for d in declarations)) + "\n\n" + rename(instructions)
