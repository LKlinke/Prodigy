"""The forward semantics with positional arguments in a detached session, for tests that pass an
:data:`~prodigy.analysis.context.Analyzer` (the equivalence check, the loop checks)."""
from typing import Tuple

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import Analyzer
from prodigy.analysis.session import AnalysisSession
from prodigy.analysis.tools import analyzer_in


def detached_analyzer(config: ForwardAnalysisConfig) -> Analyzer:
    """The positional semantics in a new detached session with ``config``."""
    return analyzer_in(AnalysisSession.detached(config))


def config_and_analyzer(config: ForwardAnalysisConfig) -> Tuple[ForwardAnalysisConfig, Analyzer]:
    """``config`` and :func:`detached_analyzer` of it, for ``check_equivalence(p, q, *config_and_analyzer(c))``."""
    return config, detached_analyzer(config)
