"""
Direct calls without a session (#195): there is no current session; `compute_discrete_distribution` and
`compute_semantics` make a new detached session with the given configuration for each call, or use the one passed
with `session=`. All parts of a run share its session.
"""
import pytest

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.analysis.context import ProgramState
from prodigy.analysis.session import AnalysisSession, compute_discrete_distribution, compute_semantics
from prodigy.distribution.measure import GFMeasure
from prodigy.language import parse_program

PROGRAM = """
x: nat;
y: nat;
x = bernoulli(1/2);
observe(x == 1);
y = bernoulli(1/2);
observe(y == 1);
query Pr[x == 1];
query Ex[y];
"""


def _sessions_of_a_run(monkeypatch):
    seen = []
    original = AnalysisSession.on_normalize

    def on_normalize(self, error_prob):
        seen.append(self)
        return original(self, error_prob)

    monkeypatch.setattr(AnalysisSession, "on_normalize", on_normalize)
    return seen


def test_one_detached_session_for_a_whole_run(monkeypatch):
    # both observe statements and both queries are booked in the session made for the call
    seen = _sessions_of_a_run(monkeypatch)
    config = ForwardAnalysisConfig(use_latex=True)
    program = parse_program(PROGRAM)
    compute_discrete_distribution(program, GFMeasure.one(config.factory, *program.variables), config)
    assert len(seen) >= 2 and all(session is seen[0] for session in seen)
    assert seen[0].detached_session and seen[0].config is config
    assert len(seen[0].queries) == 2


def test_each_direct_call_gets_its_own_session(monkeypatch):
    seen = _sessions_of_a_run(monkeypatch)
    config = ForwardAnalysisConfig()
    program = parse_program(PROGRAM)
    for _ in range(2):
        compute_discrete_distribution(program, GFMeasure.one(config.factory, *program.variables), config)
    assert len({id(session) for session in seen}) == 2


def test_a_given_session_is_used_for_the_run():
    config = ForwardAnalysisConfig()
    program = parse_program(PROGRAM)
    session = AnalysisSession.detached(config)
    compute_discrete_distribution(program, GFMeasure.one(config.factory, *program.variables), config, session=session)
    assert len(session.queries) == 2
    start, zero = GFMeasure.one(config.factory, "x", "y"), GFMeasure.empty(config.factory, "x", "y")
    compute_semantics(program.instructions[-1:], ProgramInfo(program), ProgramState(start, zero), session=session)
    assert len(session.queries) == 3


def test_the_configuration_of_a_given_session_must_match():
    program = parse_program(PROGRAM)
    session = AnalysisSession.detached(ForwardAnalysisConfig())
    other = ForwardAnalysisConfig(use_latex=not session.config.use_latex)
    with pytest.raises(ValueError, match="configuration"):
        compute_discrete_distribution(program, GFMeasure.one(other.factory, *program.variables), other, session=session)

