"""
The candidate generator ``RationalFunctionEnumeration`` (:class:`RationalFunctionEnumeration`): enumerates
templates (rational functions or polynomials with unknown coefficients) up to a degree, solves the fixed-point
equation I = G + ⟦body⟧(⟨I⟩_guard) for the coefficients and keeps the solutions that pass the exact fixed-point
check.

The search is bounded: the template heuristic enumerates finitely many templates up to a maximal
degree, and an optional time limit stops it (also in the middle of a solver call, which can take
arbitrarily long for a single template). A second, shorter time limit per template skips a template
whose system the solver does not solve quickly, so that one expensive template does not use up the whole
time. If no invariant is found within the bounds, :class:`SynthesisBoundReached` is raised; the analysis
then has no result (``unknown``).
"""
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, NoReturn, Optional, Sequence, Tuple, Union

import sympy
from sympy.polys.polyerrors import BasePolynomialError
from prodigy.language import WhileInstr

from prodigy.analysis.config import ForwardAnalysisConfig
from prodigy.analysis.context import Frame, ProgramState
from prodigy.analysis.loops.api import Candidate, CandidateKind, LoopTask
from prodigy.analysis.loops.invariants.exact.heuristics.strategies import SynthesisStrategies, SynthesisStrategy
from prodigy.analysis.loops.invariants.exact.heuristics.templates.polynomial_function import PolynomialEnumeration
from prodigy.analysis.loops.invariants.exact.heuristics.templates.rational_function import MAX_NUMERATOR_COEFFICIENTS
from prodigy.analysis.loops.invariants.exact.candidate import candidate_measure, is_occupation_time_fixed_point
from prodigy.analysis.loops.rules.common import three_valued
from prodigy.analysis.loops.invariants.exact.template_solver import solve_template
from prodigy.analysis.exceptions import VerificationError
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.analysis.solver.solver_type import SolverType
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import Measure, function_of, sign_verdict
from prodigy.distribution.gf.rules.equality import engine_text, sympify_distribution
from prodigy.distribution.values import Proven
from prodigy.util.color import Style
from prodigy.util.logger import log_setup
from prodigy.util.time_limit import TimeLimitReached as _TimeLimitReached, time_limit as _time_limit

logger = log_setup(str(__name__).rsplit(".", maxsplit=1)[-1], logging.DEBUG)

Candidates = List[Tuple[GeneratingFunction, Union[bool, None]]]

_SYNTHESIS = "the search for a generating function as an invariant"
"""What needs the formula of the start of the loop (:func:`~prodigy.distribution.measure.function_of`)."""

DEFAULT_SYNTHESIS_TIME_LIMIT = 60
"""Default time limit of the synthesis in seconds (strategy parameter ``time_limit`` of
``rational-function-enumeration``)."""

DEFAULT_TEMPLATE_TIME_LIMIT = 5
"""Default time limit per template in seconds (strategy parameter ``template_time_limit`` of
``rational-function-enumeration``): a template whose fixed-point system takes longer is skipped."""


class SynthesisBoundReached(VerificationError):
    """No occupation invariant was found within the bounds of the synthesis (all templates up to the maximal
    degree tried, or the time limit reached). ``details["reason"]`` is ``"degree"`` or ``"time_limit"``;
    the verdict is ``unknown``: an invariant of a higher degree, or a non-rational one, may exist.

    ``details["candidates"]`` lists the fixed points found whose coefficients could not be shown to be
    non-negative (at most :data:`MAX_REPORTED_CANDIDATES`); they are only candidates, not results, and
    ``messages`` names them for the loop's messages."""

    def __init__(self, message: str = "", details: Optional[Dict[str, Any]] = None,
                 messages: Sequence[str] = ()):
        super().__init__(message, details)
        self.messages: List[str] = list(messages)


MAX_REPORTED_CANDIDATES = 5
"""At most this many undecided fixed points are reported as candidates."""

MAX_REPORTED_SOLVER_ERRORS = 3
"""At most this many distinct solver errors are reported in the loop's messages."""


class _TemplateTimeLimitReached(_TimeLimitReached):
    """Raised by the alarm of the time limit of a single template; the synthesis goes on with the next one."""


def _template_kind(strategy: SynthesisStrategy) -> str:
    return "polynomial" if isinstance(strategy.template_heuristics, PolynomialEnumeration) else "rational"


def _max_degree(strategy: SynthesisStrategy) -> Optional[int]:
    """The degree bound of the strategy's templates (``None`` if they are enumerated without bound)."""
    degree = getattr(strategy.template_heuristics, "max_deg", None)
    return degree if isinstance(degree, int) and degree >= 0 else None


def _template_solutions(template: GeneratingFunction, phi: GeneratingFunction,
                        prog_info: ProgramInfo) -> Optional[List[Dict[sympy.Symbol, sympy.Expr]]]:
    """Solutions of the template's fixed-point equation ``template = phi`` (see :mod:`template_solver`);
    ``None`` if the conditions on the denominator could not be solved."""
    program_parameters = {str(param) for param in prog_info.program.parameters}
    unknowns = sorted(template.parameters - program_parameters)
    # unknowns that occur only linearly in the template's numerator are solved by linear algebra, all others
    # (those of the denominator) by the conditions on them
    numerator, denominator = sympy.fraction(sympy.together(sympify_distribution(template)))
    linear = [sympy.Symbol(name) for name in unknowns if sympy.Symbol(name) not in denominator.free_symbols]
    if linear and sympy.Poly(numerator, *linear).total_degree() > 1:
        linear = []
    numerator_unknowns = linear
    denominator_unknowns = [sympy.Symbol(name) for name in unknowns if sympy.Symbol(name) not in linear]
    variables = [sympy.Symbol(str(var)) for var in prog_info.program.variables]
    parameters = [sympy.Symbol(name) for name in sorted((template.parameters | phi.parameters)
                                                        - set(unknowns))]
    # the difference in SymPy: together() in the solver combines it, cheaper than the engine's subtraction
    equation = sympify_distribution(template) - sympify_distribution(phi)
    return solve_template(equation, numerator_unknowns, denominator_unknowns, variables, parameters)


def _solver_failed(template: GeneratingFunction, exc: Exception, stats: Dict[str, int], errors: List[str]) -> None:
    """Records that the solver failed on the template ``template``: the template has no candidate."""
    logger.info("The solver failed on the template %s: %r", template, exc)
    stats["failed"] += 1
    if isinstance(exc, RecursionError):
        # SymPy's parser recurses once per nesting level and the string form of a large GiNaC expression nests
        # too deeply (#341). The template stays undecided; no candidate comes out of it.
        error = "RecursionError: a template's expression is too large for SymPy to read; the template stays undecided"
    else:
        error = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    if error not in errors:
        errors.append(error)


def _solve_fixed_point_equation(candidate: GeneratingFunction, phi_inv: GeneratingFunction, prog_info: ProgramInfo,
                                config: ForwardAnalysisConfig) -> Optional[List[Dict[Any, Any]]]:
    """The solver's proposals for the template's coefficients (an empty list: none), ``None`` if the
    solver could not decide the template."""
    if config.solver_type == SolverType.SYMPY:
        # linear in the numerator coefficients (#281)
        return _template_solutions(candidate, phi_inv, prog_info)
    solver = SolverType.make(config.solver_type)
    # Check equality between the iterated expression and the invariant.
    is_solution, solution_candidates = solver.solve(candidate, phi_inv)
    if is_solution is False or is_solution is None:
        return []
    return solution_candidates


@dataclass
class _TemplateSearch:
    """One run of the synthesis for a loop: what every template is checked against, and what the run records."""

    frame: Frame
    loop: WhileInstr
    distribution: Measure
    strategy: SynthesisStrategy
    stats: Dict[str, int] = field(default_factory=lambda: {"tried": 0, "failed": 0, "skipped": 0})
    signs: Dict[str, Optional[bool]] = field(default_factory=dict)
    """The certified fixed points that the strategy's positivity rule does not decide, in lowest terms, with the
    answer of the premise ``non_negative(I)`` (once per function; ``None``: undecided)."""
    errors: List[str] = field(default_factory=list)
    """The distinct errors of the solver (#305)."""

    @property
    def undecided(self) -> List[str]:
        """The certified fixed points whose non-negativity is not decided."""
        return [function for function, positive in self.signs.items() if positive is None]

    @property
    def variables(self) -> List[str]:
        """The program's variables."""
        return list(self.frame.program.program.variables)

    def phi(self, template: GeneratingFunction) -> GeneratingFunction:
        """One step of the occupation-time step, Ψ(template) = distribution + ⟦body⟧(⟨template⟩_guard)."""
        zero_dist = self.frame.config.factory.parse("0", *self.variables)
        step = self.frame.run(self.loop.body, ProgramState(template.restrict(self.loop.cond), zero_dist))
        # is_literally_zero, not `!= zero_dist`: equality also compares the parameters, and the program's parameters
        # (e.g. a probability p) occur in the error term but not in the constant 0
        if not step.error.is_literally_zero():
            raise NotImplementedError("Currently invariant synthesis does not support conditioned distributions.")
        return function_of(self.distribution, _SYNTHESIS) + step.dist

    def proposals(self, template: GeneratingFunction, phi: GeneratingFunction) -> Optional[List[Dict[Any, Any]]]:
        """The solver's proposals for the template's coefficients, without the all-zero ones and those that make
        the denominator zero; ``None`` if the solver could not decide the template (recorded as failed)."""
        try:
            candidates = _solve_fixed_point_equation(template, phi, self.frame.program, self.frame.config)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # Any error of the solver (e.g. SymPy's IndexError in minsolve_linear_system, #305) only means that
            # this template yields no candidate; skipping it is sound, since only candidates that pass the exact
            # fixed-point check are ever reported. The time limits are BaseExceptions and pass through.
            _solver_failed(template, exc, self.stats, self.errors)
            return None
        if candidates is None:
            self.stats["failed"] += 1
            return None
        logger.debug("Filter solutions in: %s", candidates)
        # only computed when there are candidates (the engine's subtraction is not free)
        denominator = sympify_distribution(template - phi).as_numer_denom()[1] if candidates else sympy.S.One
        solutions: List[Dict[Any, Any]] = []
        for candidate in candidates:
            if all(value == 0 for value in candidate.values()) or denominator.subs(candidate).equals(0):
                continue
            if candidate not in solutions:
                solutions.append(candidate)
        return solutions

    def classify(self, template: GeneratingFunction, solution: Dict[Any, Any]) -> Optional[Tuple[GeneratingFunction,
                                                                                              Optional[bool]]]:
        """The template instance of ``solution`` if it is a proven fixed point and not shown to have a negative
        coefficient, with whether its coefficients are shown to be non-negative (``None``: undecided)."""
        instance = sympify_distribution(template).subs(solution).ratsimp()
        # The solver's solution is only a proposal (its values pass through string conversions).
        dist = self.frame.config.factory.parse(engine_text(instance).replace("**", "^"), *self.variables)
        if not is_occupation_time_fixed_point(self.frame, self.loop, self.distribution, dist).proven:
            logger.info("Discarding the solution %s: the fixed-point equation is not proven.", solution)
            return None
        # Non-negative coefficients are in general hard to decide (not known to be decidable): the strategy's rule
        # first, then every rule of the premise, as for a given invariant. A refuted sign discards the solution.
        positive = self.strategy.positivity_heuristics.is_positive(instance)
        if positive is None:
            # larger templates give the same function again, and the rules of the premise are costly
            key = str(sympy.cancel(instance))
            if key not in self.signs:
                self.signs[key] = three_valued(sign_verdict(
                    candidate_measure(self.frame.config, self.variables, dist)))
            positive = self.signs[key]
        logger.debug("Possible solution: %s", solution)
        if positive is None:
            self.frame.context.report(f"{Style.CYAN}Possible invariant: {instance}{Style.RESET}{Style.CLEARTOEND}")
        elif positive:
            self.frame.context.report(f"{Style.GREEN}Invariant: {instance}{Style.RESET}{Style.CLEARTOEND}")
        else:
            if self.frame.config.show_all_invs:
                self.frame.context.report(f"{Style.RED}Spurious invariant: {instance}{Style.RESET}{Style.CLEARTOEND}")
            return None
        return dist, positive


def _solutions(template: GeneratingFunction, search: _TemplateSearch) -> Tuple[Candidates, bool]:
    """The certified fixed points among the instances of the template ``template`` and whether one of
    them was shown to have non-negative coefficients. Certified fixed points whose non-negativity is not
    decided are also added to ``search.undecided``. If the solver fails on the template (raises), the template
    has no candidate and the error is added to ``search.errors`` (#305)."""
    logger.debug("Check Invariant candidate %s", template)
    phi = search.phi(template)
    solutions = search.proposals(template, phi)
    result: Candidates = []
    for solution in solutions or []:
        found = search.classify(template, solution)
        if found is not None:
            result.append(found)
    return result, any(positive is True for _, positive in result)


def _effective_degree(strategy: SynthesisStrategy) -> Optional[int]:
    """The largest degree the templates actually reach (smaller than the bound for templates too large to
    build, see ``RationalFunctionMaxDeg.effective_max_deg``)."""
    degree = getattr(strategy.template_heuristics, "effective_max_deg", None)
    return degree if isinstance(degree, int) else _max_degree(strategy)


@dataclass(frozen=True)
class SynthesisRun:
    """The bounds and the progress callback of one synthesis run."""

    time_limit: Optional[float] = None
    """The time limit of the whole search in seconds (``None``: none)."""
    template_time_limit: Optional[float] = None
    """A template that takes longer is skipped (only where the time limit can interrupt a solver call, see
    :func:`~prodigy.util.time_limit.time_limit`)."""
    progress: Optional[Callable[[int], None]] = None
    """Called with the number of templates tried so far."""


def _bound_message(reason: str, search: _TemplateSearch, run: SynthesisRun) -> str:
    strategy, stats, undecided = search.strategy, search.stats, search.undecided
    time_limit, template_time_limit = run.time_limit, run.template_time_limit
    degree = _max_degree(strategy)
    found = f"No {_template_kind(strategy)} occupation invariant"
    effective = _effective_degree(strategy)
    left_out = ""
    if degree is not None and effective is not None and effective < degree:
        found += f" up to degree {effective}"
        left_out = f" Templates of a higher degree up to {degree} have more than {MAX_NUMERATOR_COEFFICIENTS} " \
                   "coefficients in the numerator and are left out."
    elif degree is not None:
        found += f" up to degree {degree}"
    tried = f"{stats['tried']} template{'s' if stats['tried'] != 1 else ''} tried"
    if stats["skipped"]:
        tried += f", {stats['skipped']} of them skipped after the time limit of {template_time_limit:g} s " \
                 "per template"
    if reason == "time_limit":
        message = f"Stopped after the time limit of {time_limit:g} s: {found[0].lower()}{found[1:]} found " \
                  f"({tried})."
    else:
        message = f"{found} found ({tried})."
    message += left_out
    if undecided:
        message += f" {len(undecided)} fixed point(s) were found whose coefficients could not be shown to be " \
                   "non-negative (reported as candidates, not as results)."
    if stats["failed"]:
        message += f" The solver could not solve {stats['failed']} template(s)."
    return message


def _search(frame: Frame, loop: WhileInstr, distribution: Measure, strategy: SynthesisStrategy,
            run: SynthesisRun) -> Candidates:
    """Searches the templates of ``strategy`` for occupation invariants of ``loop``, running the body in ``frame``.

    Returns the certified fixed points of the first template that has one with provably non-negative
    coefficients. Raises :class:`SynthesisBoundReached` if there is none among the templates (the
    template heuristic bounds their degree) or the search takes longer than the run's ``time_limit``."""
    logger.debug("Invariant Synthesis for loop %s with initial distribution %s.", loop, distribution)
    frame.context.report(f"{Style.YELLOW}Invariant synthesis initiated...{Style.RESET}")
    if distribution.is_literally_zero():
        # Ψ(I) = ⟦body⟧(⟨I⟩_guard) is linear, so 0 is its least fixed point (e.g. an inner loop that is never
        # entered); the templates exclude the all-zero solution
        frame.context.report(f"{Style.GREEN}Invariant: 0{Style.RESET}{Style.CLEARTOEND}")
        return [(function_of(distribution, _SYNTHESIS), True)]
    search = _TemplateSearch(frame, loop, distribution, strategy)
    try:
        with _time_limit(run.time_limit) as expired:
            # enumerate potential candidates given by a heuristic
            for template in strategy.template_heuristics.generate():
                if expired():
                    raise _TimeLimitReached()
                result = _try_template(template, search, run)
                # Just return if we know that not all invariants are spurious.
                if result is not None:
                    return result
    except _TimeLimitReached:
        _bound_reached("time_limit", search, run)
    _bound_reached("degree", search, run)


class RationalFunctionEnumeration:
    """The candidate generator ``RationalFunctionEnumeration``: enumerates rational-function templates up to a degree
    (the strategy parameter ``max_degree``, the template heuristic of the settings) and solves for their parameters.
    Built per loop from the task; iterating it runs the search (bounded by the parameters ``time_limit`` and
    ``template_time_limit``) and yields the fixed points of the occupation-time step it found, certified ones (with
    provably non-negative coefficients) first, so that the default candidate 0 is a certified one (#337). Their
    fixed-point equations are proven. Raises :class:`SynthesisBoundReached` (verdict unknown) if there is none up to
    the degree bound or within the time limit."""

    def __init__(self, task: LoopTask, stop: object):
        del stop  # the strategy chooses among all candidates
        self.task = task

    def __iter__(self) -> Iterator[Candidate[GeneratingFunction]]:
        task = self.task
        strategy: SynthesisStrategy = SynthesisStrategies.from_config(task.config, task.prog_info.variables.keys(),
                                                                      task.param("max-degree"))
        run = SynthesisRun(time_limit=task.param("time-limit"), template_time_limit=task.param("template-time-limit"),
                           progress=lambda tried: task.progress(tried, None, f"{tried} template(s) tried"))
        invariants = _search(task.frame, task.instruction, task.distribution, strategy, run)
        equation = Proven("the enumeration accepts only proven fixed points (is_occupation_time_fixed_point)")
        for invariant, positive in sorted(invariants, key=lambda elem: 1 if elem[1] else 0, reverse=True):
            yield Candidate(CandidateKind.SUPERINVARIANT, invariant, str(invariant), type(self).__name__,
                            nonnegative=positive, equation=equation)


def _try_template(template: GeneratingFunction, search: _TemplateSearch, run: SynthesisRun) -> Optional[Candidates]:
    """The certified fixed points of the template if one of them has provably non-negative coefficients."""
    search.frame.context.report(f"{Style.YELLOW}Invariant candidate: {template}{Style.RESET}{Style.CLEARTOEND}",
                                end="\r")
    search.stats["tried"] += 1
    try:
        with _time_limit(run.template_time_limit, _TemplateTimeLimitReached):
            result, inv_found = _solutions(template, search)
    except _TemplateTimeLimitReached:
        logger.info("Skipping the template %s after %s s.", template, run.template_time_limit)
        search.stats["skipped"] += 1
        return None
    except BasePolynomialError as exc:
        # e.g. HeuristicGCDFailed('no luck') outside the solver call (in the engine or the
        # fixed-point check): this template cannot be decided, try the next one
        _solver_failed(template, exc, search.stats, search.errors)
        return None
    finally:
        if run.progress is not None:
            run.progress(search.stats["tried"])
    return result if inv_found else None


def _bound_reached(reason: str, search: _TemplateSearch, run: SynthesisRun) -> NoReturn:
    """Raises :class:`SynthesisBoundReached` for a search that found no certified invariant."""
    stats, undecided, errors, strategy = search.stats, search.undecided, search.errors, search.strategy
    time_limit, template_time_limit = run.time_limit, run.template_time_limit
    search.frame.context.report(Style.CLEARTOEND, end="")
    message = _bound_message(reason, search, run)
    candidates = undecided[:MAX_REPORTED_CANDIDATES]
    details: Dict[str, Any] = {
        "type": "rational-function-enumeration",
        "verdict": "unknown",
        "reason": reason,
        "template": _template_kind(strategy),
        "max_degree": _max_degree(strategy),
        "effective_max_degree": _effective_degree(strategy),
        "time_limit": time_limit,
        "template_time_limit": template_time_limit,
        "templates_tried": stats["tried"],
        "templates_failed": stats["failed"],
        "templates_skipped": stats["skipped"],
        "unproven_fixed_points": len(undecided),
        "candidates": candidates,
        "solver_errors": errors[:MAX_REPORTED_SOLVER_ERRORS],
    }
    messages = [f"Candidate occupation invariant (not certified, its coefficients could not be shown to be "
                f"non-negative): {candidate}" for candidate in candidates]
    if len(undecided) > len(candidates):
        messages.append(f"… {len(undecided) - len(candidates)} further candidate(s) omitted.")
    messages += [f"Solver error on a template (the template was skipped): {error}"
                 for error in errors[:MAX_REPORTED_SOLVER_ERRORS]]
    if len(errors) > MAX_REPORTED_SOLVER_ERRORS:
        messages.append(f"… {len(errors) - MAX_REPORTED_SOLVER_ERRORS} further solver error(s) omitted.")
    raise SynthesisBoundReached(message, details=details, messages=messages)
