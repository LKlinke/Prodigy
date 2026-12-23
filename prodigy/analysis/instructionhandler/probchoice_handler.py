from __future__ import annotations

import logging
from prodigy.language import ChoiceInstr

from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.exceptions import InvalidProbabilityError
from prodigy.distribution.errors import NotAProbabilityError
from prodigy.distribution.state_parts import checked_probability, expression_variables
from prodigy.distribution.transformable import T
from prodigy.util.logger import log_setup

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)


def handle(frame: Frame, instruction: ChoiceInstr, state: ProgramState[T]) -> ProgramState[T]:
    """
    A probabilistic choice ``{lhs} [p] {rhs}``. If ``p`` does not depend on the program state,
    both branches run on the whole distribution and are weighted with ``p`` and ``1 - p``.
    Otherwise the distribution is split into the part weighted with ``p`` and the rest
    (:meth:`~prodigy.distribution.distribution.Distribution.weighted`): the left branch runs on the first, the right
    branch on the second. The semantics is linear, so this is the same as running both branches in every state.
    """
    distribution = state.dist
    try:
        if not expression_variables([instruction.prob]) & distribution.variables:
            checked_probability(instruction.prob, f"The probability {instruction.prob} of the probabilistic choice")
            lhs = frame.run(instruction.lhs, state)
            rhs = frame.run(instruction.rhs, state)
            logger.info("Combining PChoice branches.\n%s", instruction)
            return ProgramState(lhs.dist.mix(instruction.prob, rhs.dist),
                                lhs.error.mix(instruction.prob, rhs.error))
        logger.info("Weighting the distribution with the probability %s", instruction.prob)
        left, right = distribution.weighted(instruction.prob)
    except NotAProbabilityError as error:
        raise InvalidProbabilityError(str(error)) from error
    zero = state.error.zero()
    lhs = frame.run(instruction.lhs, ProgramState(left, zero))
    rhs = frame.run(instruction.rhs, ProgramState(right, zero))
    logger.info("Combining PChoice branches.\n%s", instruction)
    return ProgramState(lhs.dist + rhs.dist, state.error + lhs.error + rhs.error)
