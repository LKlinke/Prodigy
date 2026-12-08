"""
A loop that runs several times (e.g. inside another loop) reports one summary of its executions instead of
the messages of all of them (#229).
"""

import pytest
import sympy

from prodigy.analysis.loop_strategies import Bound
from prodigy.analysis.session import AnalysisSession, LoopRecord
from prodigy.language import parse_program
from tests.examples.catalog import example

YULE_SIMON = example("yule_simon_coins")


def _record() -> LoopRecord:
    return LoopRecord(loop=None, cond="c == 1", strategy="iterate", params={})


def test_one_execution_keeps_its_messages():
    record = _record()
    record.add_outcome(Bound.LOWER, ["Lower bound after 3 iterations; mass 1/8 is still inside the loop."])
    assert record.to_json()["messages"] == ["Lower bound after 3 iterations; mass 1/8 is still inside the loop."]


def test_identical_messages_of_several_executions_are_kept_once():
    record = _record()
    for _ in range(3):
        record.add_outcome(Bound.EXACT, ["Exact: I is a fixed point."])
    assert record.to_json()["messages"] == ["Exact: I is a fixed point."]


def test_differing_messages_of_several_executions_become_one_summary():
    record = _record()
    record.add_outcome(Bound.EXACT, ["Exact: no mass is left inside the loop after 3 iterations.", "Note."])
    for mass in ("1/8", "1/16"):
        record.add_outcome(Bound.LOWER, [f"Lower bound after 3 iterations; mass {mass} is still inside the loop.",
                                         "Note."])
    record.residual = sympy.Rational(3, 16)
    record.add_message("A note of the session.")
    assert record.to_json()["messages"] == [
        "Note.",
        "3 executions: lower bound in 2, exact in 1; in total, mass 3/16 is still inside the loop.",
        "A note of the session.",
    ]


@pytest.mark.slow
def test_inner_loop_of_yule_simon_reports_one_summary():
    source = YULE_SIMON.read_text(encoding="utf-8")
    session = AnalysisSession(parse_program(source, "ppy"), source=source, capture_output=True,
                              decisions={"0": "iterate:iterations=8", "1": "iterate:iterations=30"})
    result = session.run().to_json()
    inner = next(loop for loop in result["loops"] if str(loop["id"]) == "1")
    assert inner["kind"] == Bound.LOWER
    assert inner["invocations"] == 8
    [message] = inner["messages"]
    assert message.startswith("8 executions: lower bound in 7, exact in 1; in total, mass ")
    assert message.endswith(" is still inside the loop.")
    total = sympy.Rational(message.split("mass ")[1].split(" ")[0])
    assert total == sympy.Rational(inner["residual_mass"])


def test_cli_loop_line_without_messages_has_no_dangling_colon():
    # #333: a failed loop without messages printed "loop 0 (line 8) [rational-function-enumeration] unknown: "
    # pylint: disable=import-outside-toplevel
    from click.testing import CliRunner
    from prodigy.cli import cli
    path = example("exceeding_sum")
    loop_line = 1 + [l.lstrip().startswith("while") for l in path.read_text(encoding="utf-8").splitlines()].index(True)
    result = CliRunner().invoke(cli, ["analyze", str(path), "--loop", "*=rational-function-enumeration:max-degree=0"])
    [line] = [line for line in result.output.splitlines() if line.strip().startswith("loop 0")]
    assert line.strip() == \
        f"loop 0 (line {loop_line}) [rational-function-enumeration] unknown (the strategy failed, see the error above)"
    assert not line.rstrip().endswith(":")
