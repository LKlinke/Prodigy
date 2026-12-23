"""
While loops.

The handler asks the frame's :class:`~prodigy.analysis.context.AnalysisContext` which
:mod:`loop strategy <prodigy.analysis.loops.api>` to use for a loop and runs it. The strategies live in
:mod:`prodigy.analysis.loops` and are registered by :mod:`prodigy.analysis.loops.builtin`; in the interactive CLI
they show up in the same menu, with the same prompts, as before.
"""
from __future__ import annotations

from prodigy.language import WhileInstr

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.loops.api import LoopTask
from prodigy.analysis.loops.registry import get_loop_strategy
from prodigy.distribution.measure import Measure


def handle(frame: Frame, instruction: WhileInstr, state: ProgramState[Measure]) -> ProgramState[Measure]:
    """Asks the frame's context which strategy analyses this occurrence of the loop and runs it."""
    session = frame.context
    loop = session.loops.lookup(instruction)
    decision = session.decide_loop(loop, instruction)
    strategy = get_loop_strategy(decision.strategy)
    task = LoopTask(instruction=instruction, frame=frame, state=state, loop=loop, decision=decision,
                    strategy=strategy)
    outcome = session.run_loop(task)
    return outcome.state
