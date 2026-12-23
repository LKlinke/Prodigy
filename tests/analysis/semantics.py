"""The forward semantics for tests: on generating functions as input and output (:func:`output_of`), and with positional
arguments in a detached session, for tests that pass an :data:`~prodigy.analysis.context.Analyzer` (the equivalence
check, the loop checks)."""
from typing import Optional, Tuple

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import Analyzer
from prodigy.analysis.input_distribution import proven_input
from prodigy.analysis.session import AnalysisSession, compute_discrete_distribution
from prodigy.analysis.tools import analyzer_in
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import Measure, function_of
from prodigy.language import Program


def output_of(program: Program, function: GeneratingFunction, config: ForwardAnalysisConfig,
              session: Optional[AnalysisSession] = None) -> Tuple[GeneratingFunction, GeneratingFunction]:
    """The output of ``program`` and its violation mass as functions, for the input ``function``, which is proven to be
    a measure first."""
    dist, error = output_measures(program, function, config, session)
    return function_of(dist, "a test"), function_of(error, "a test")


def output_measures(program: Program, function: GeneratingFunction, config: ForwardAnalysisConfig,
                    session: Optional[AnalysisSession] = None) -> Tuple[Measure, Measure]:
    """:func:`output_of` as measures, which are known to have finite mass if the result is exact."""
    return compute_discrete_distribution(program, proven_input(function, program), config, session=session)


def detached_analyzer(config: ForwardAnalysisConfig) -> Analyzer:
    """The positional semantics in a new detached session with ``config``."""
    return analyzer_in(AnalysisSession.detached(config))


def config_and_analyzer(config: ForwardAnalysisConfig) -> Tuple[ForwardAnalysisConfig, Analyzer]:
    """``config`` and :func:`detached_analyzer` of it, for ``check_equivalence(p, q, *config_and_analyzer(c))``."""
    return config, detached_analyzer(config)
