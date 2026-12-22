from __future__ import annotations

import logging

from prodigy.language import ObserveInstr

from prodigy.analysis.context import Frame, ProgramState
from prodigy.distribution.transformable import T
from prodigy.util.logger import log_setup

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def handle(frame: Frame, instruction: ObserveInstr, state: ProgramState[T]) -> ProgramState[T]:
    """``observe(c)``: the part that violates c leaves the distribution and is added to the violation mass (as a
    distribution over the second-order variables, if the program has some)."""
    sat_part, unsat_part = state.dist.split(instruction.cond)
    violated = unsat_part.eliminate(*(unsat_part.variables - (frame.program.so_vars or frozenset())))
    return ProgramState(sat_part, state.error + violated)
