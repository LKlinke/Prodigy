"""Input distributions in closed form are accepted only when they are proven to be distributions (#296):
a power series at 0 with non-negative coefficients and finite mass."""
import time

import pytest
from click.testing import CliRunner

from prodigy.analysis.session import compute_discrete_distribution
from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.input_distribution import InputDistributionError, input_distribution_from_text, proven_input
from prodigy.analysis.session import AnalysisSession
from prodigy.cli import cli
from prodigy.distribution.gf.rules.finite_measure import check_input_expression
from prodigy.distribution.measure import GFMeasure, as_unproven_measure, function_of
from prodigy.language import parse_program
from prodigy.web.app import create_app
from tests.distribution.engines import ENGINES, ENGINE_NAMES

PROGRAM = """x: nat;
y: nat;
x = x + 1;
query Pr[x == 1];
"""

VALID = {
    "finite": "1/2*x + 1/4*x^2*y + 1/4",
    "geometric": "1/(2 - x)",
    "poisson": "exp(3*(x - 1))",
    "two geometrics": "1/((2 - x)*(3 - y))*2",
    "joint": "x*y/(3 - x - y)",
    "poisson times finite": "exp(2*x - 2)*(1/2 + y/2)",
}

REFUTED = {
    "signed": ("1 - x", "negative"),
    "signed rational": ("x/(2 - x) - x^2/2", "negative"),
    "divergent": ("1/(1 - x)", "infinite"),
    "pole inside the unit disc": ("1/(1 - 2*x)", "infinite"),
    "pole at 0": ("1/x", "pole at 0"),
    # a negative dominant pole: the signs alternate (#431 decides it; before, it was not proven)
    "alternating": ("1/(1 + x)", "negative"),
}

UNPROVEN = {
    "double irrational pole": "(7/13*(3*x^3 - 16*x)/(x^2 + 8*x - 16))^2",
    "exp with negative coefficients": "exp(-x)",
    "root": "sqrt(x)",
    "parameter: real;": "p*x + 1 - p",
}


@pytest.fixture(params=ENGINES, ids=lambda e: e.name.lower())
def config(request):
    return ForwardAnalysisConfig(engine=request.param)


def _program(parameters=""):
    return parse_program(parameters + PROGRAM)


@pytest.mark.parametrize("text", VALID.values(), ids=VALID.keys())
def test_valid_inputs_are_accepted(config, text):
    program = _program()
    dist = input_distribution_from_text(config, text, program)
    result, _ = compute_discrete_distribution(program, dist, config)
    assert not result.is_literally_zero()


@pytest.mark.parametrize("text,reason", REFUTED.values(), ids=REFUTED.keys())
def test_refuted_inputs_are_refused(config, text, reason):
    program = _program()
    function = config.factory.parse(text, *program.variables)
    with pytest.raises(InputDistributionError, match=reason) as info:
        proven_input(function, program)
    assert info.value.details["proof"] == "refuted"
    assert "is not a distribution" in str(info.value)


@pytest.mark.parametrize("text", UNPROVEN.values(), ids=UNPROVEN.keys())
def test_unproven_inputs_are_refused(config, text):
    program = _program("""param p: real;
""")
    function = config.factory.parse(text, *program.variables)
    with pytest.raises(InputDistributionError, match="Prodigy accepts an input distribution only") as info:
        proven_input(function, program)
    assert info.value.details["proof"] == "not_proven"


def test_parameters_count_only_with_a_proven_sign():
    program = _program("""param n: nat;
param p: real;
""")
    config = ForwardAnalysisConfig()
    # an nparam is a natural number
    proven_input(config.factory.parse("(n*x + 1)/(n + 1)", *program.variables), program)
    # an rparam has no known sign, even where it is meant as a probability
    for text in ("p*x + 1 - p", "(1 - p)/(1 - p*x)", "x^n"):
        with pytest.raises(InputDistributionError) as info:
            proven_input(config.factory.parse(text, *program.variables), program)
        assert info.value.details["proof"] == "not_proven"
    # a name that is no parameter has no sign either
    assert check_input_expression("q*x + 1", ["x"]).undecided


def test_a_run_takes_only_a_proven_measure_of_finite_mass(config):
    """``compute_discrete_distribution`` proves nothing about its input: a function, a measure without a proof and one
    whose mass is not known to be finite are refused; the output of a run is a valid input again."""
    program = _program()
    function = config.factory.parse("1/(2 - x)", *program.variables)
    with pytest.raises(TypeError, match="prove it with proven_input"):
        compute_discrete_distribution(program, function, config)
    with pytest.raises(InputDistributionError, match="not proven to be a measure") as info:
        compute_discrete_distribution(program, as_unproven_measure(function, "a guess"), config)
    assert info.value.details["proof"] == "not_proven" and info.value.details["reason"] == "a guess"
    with pytest.raises(InputDistributionError, match="not known to be finite"):
        compute_discrete_distribution(program, GFMeasure.from_function(function), config)
    first, _ = compute_discrete_distribution(program, proven_input(function, program), config)
    second, _ = compute_discrete_distribution(program, first, config)
    assert function_of(second, "a test").is_equal(config.factory.parse("x^2/(2 - x)", *program.variables)).proven


def test_an_input_proven_for_other_parameter_types_is_refused(config):
    """The sign of ``n*x + 1`` is proven for a natural number n, so the measure is no input for a real n."""
    natural, real = _program("param n: nat;\n"), _program("param n: real;\n")
    dist = proven_input(config.factory.parse("(n*x + 1)/(n + 1)", *natural.variables), natural)
    compute_discrete_distribution(natural, dist, config)
    with pytest.raises(InputDistributionError, match="n") as info:
        compute_discrete_distribution(real, dist, config)
    assert info.value.details["proof"] == "not_proven"
    # as a series in a variable n, (n*x + 1)/(n + 1) = 1 - n + ... has negative coefficients
    with pytest.raises(InputDistributionError, match="n is a parameter in the proof") as info:
        compute_discrete_distribution(_program("n: nat;\n"), dist, config)
    assert info.value.details["proof"] == "not_proven"


def test_unsafe_text_is_refused_before_any_engine_sees_it():
    program = _program()
    with pytest.raises(InputDistributionError, match="contains characters"):
        input_distribution_from_text(ForwardAnalysisConfig(), "__import__('os').system('true')", program)
    with pytest.raises(InputDistributionError, match="neither program variables nor parameters"):
        input_distribution_from_text(ForwardAnalysisConfig(), "z/2 + 1/2", program)


@pytest.mark.parametrize("text", ["1 - x", "1/(1 - x)"])
def test_session_reports_a_refused_input_as_error(config, text):
    session = AnalysisSession(parse_program(PROGRAM), source=PROGRAM, config=config, input_distribution=text,
                              capture_output=True)
    result = session.run().to_json()
    assert result["status"] == "error"
    assert result["error"]["type"] == "InputDistributionError"
    assert result["error"]["details"]["proof"] == "refuted"
    assert "verdict" not in result["error"]  # explained as the verdict on an invariant
    assert result["queries"] == []


@pytest.mark.parametrize("engine", ENGINE_NAMES)
@pytest.mark.parametrize("command", ["main", "analyze"])
def test_cli_refuses_invalid_inputs(tmp_path, engine, command):
    program = tmp_path / "program.ppy"
    program.write_text(PROGRAM)
    runner = CliRunner()
    accepted = runner.invoke(cli, ["--engine", engine, command, str(program), "1/(2 - x)"])
    assert accepted.exit_code == 0, accepted.output
    for text, reason in [("1 - x", "negative"), ("1/(1 - x)", "infinite")]:
        refused = runner.invoke(cli, ["--engine", engine, command, str(program), text])
        assert refused.exit_code == 1, refused.output
        assert reason in refused.output and "is not a distribution" in refused.output
        assert "Traceback" not in refused.output


@pytest.mark.parametrize("command", [["synthesize", "--invariant", "1"], ["analyze", "--loop", "0=cfos:subinvariant=1"]])
def test_cli_loop_commands_refuse_invalid_inputs(tmp_path, command):
    program = tmp_path / "program.ppy"
    program.write_text("""x: nat;
c: nat;
while (c == 0) {
    {
        c = 1;
    } [1/2] {
        x = x + 1;
    }
}
""")
    refused = CliRunner().invoke(cli, [command[0], str(program), *command[1:], "1 - x"])
    assert refused.exit_code == 1, refused.output
    assert "is not a distribution" in refused.output


def _wait_for(client, job_id, host, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = client.get(f"/api/jobs/{job_id}", headers=host).get_json()
        if status["state"] not in ("starting", "running"):
            return status
        time.sleep(0.1)
    raise AssertionError("analysis did not finish")


@pytest.fixture(scope="module")
def client():
    app = create_app(time_limit=30, max_jobs=2)
    yield app.test_client()
    app.extensions["prodigy_jobs"].shutdown()


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_web_refuses_invalid_inputs(client, engine):
    host = {"Host": "localhost:8080"}
    expected = {"1/(2 - x)": "ok", "1 - x": "error", "1/(1 - x)": "error", "1/(1 - 2*x)": "error"}
    for text, status in expected.items():
        response = client.post("/api/analyze", json={"source": PROGRAM, "engine": engine,
                                                     "input_distribution": text}, headers=host)
        assert response.status_code == 202, response.get_json()
        result = _wait_for(client, response.get_json()["job"], host)["result"]
        assert result["status"] == status, (text, result.get("error"))
        if status == "error":
            assert result["error"]["type"] == "InputDistributionError"
            assert "is not a distribution" in result["error"]["message"]


@pytest.mark.parametrize("text", ["1 - sqrt(1 - x)", "1/2 - sqrt(1 - x)/2", "1 - sqrt(1 - x/2)", "3 - 2*(1 - x)^(1/3)"])
def test_constant_coefficient_is_the_series_value_at_0(text):
    # #355: the constant coefficient of 1 - sqrt(1 - x) is 0, not that of its summand -sqrt(1 - x)
    assert check_input_expression(text, ["x"]).proven


@pytest.mark.parametrize("text, reason", [("1 - 2*sqrt(1 - x)", "coefficient of 1 is -1"),
                                          ("1 + sqrt(1 - x)", "coefficient of x is -1/2")])
def test_really_negative_coefficients_of_fractional_powers_are_refused(text, reason):
    verdict = check_input_expression(text, ["x"])
    assert verdict.refuted and reason in verdict.reason, verdict.reason


@pytest.mark.parametrize("text", ["(-2+y)^(-1)*(-1+sqrt(1-x))", "(1 - sqrt(1 - x))/(2 - y)"])
def test_the_sign_order_of_factors_does_not_matter(text):
    """GiNaC prints ``(1 - sqrt(1 - x))/(2 - y)`` with negated factors (#428)."""
    assert check_input_expression(text, ("x", "y")).proven


def test_negated_factors_do_not_prove_a_negative_series():
    # 1/(y - 2) alone has negative coefficients, and so has (1 - sqrt(1 - x)) / (y - 2)
    assert check_input_expression("(-2+y)^(-1)", ("x", "y")).refuted
    assert not check_input_expression("(1 - sqrt(1 - x))/(y - 2)", ("x", "y")).proven
