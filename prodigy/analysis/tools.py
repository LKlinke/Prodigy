"""
The analysis tools beside the session, as the front ends (``prodigy.cli``, ``prodigy.web``) use them (T8 of
``docs/source/architecture.md``).

The front-end API of the analysis is the session, the result, the configuration, the loop registry, the trace,
the values, the checks and the exceptions (their own modules), and this module: what the CLI's extra commands
and the GUI's extra endpoints need from the analysis, re-exported from the modules that implement it. Front ends
import nothing else from ``prodigy.analysis`` (``tests/test_layering.py``), so the modules behind this one can be
moved or split without touching a front end; only the imports here follow.

This module owns no logic. Grouped by what the front ends do with it:

- running instructions in a given session (``prodigy`` subcommands for single loops; ``compute_semantics`` itself is
  in :mod:`prodigy.analysis.session`): :func:`frame_in`, :func:`analyzer_in`, :class:`ProgramInfo`, initial
  distributions from text;
- the option enums of the loop strategies (choices of the CLI and the GUI) and their defaults;
- occupation invariants: the generators ``UserInput`` and ``RationalFunctionEnumeration`` (``prodigy
  invariant_synthesis``), the check of a finite occupation subinvariant (``prodigy
  check_finite_occupation_subinvariant``) and the linear program (``prodigy linear_program_search``); the names of
  v0.6 (``evt_invariant_check``, ``synthesize_evt_invariants``, ``evt_subinvariant_verification``) are deprecated
  functions that forward to them until v0.8.0;
- independence of variables (``prodigy independent_vars``);
- the comparison of two programs (``prodigy check_equality``, the GUI's compare mode);
- the joint view of two variables (GUI), the program's assigned distribution variables (GUI diagnostics);
- candidates of a language model (GUI suggestions; the answer is untrusted and validated there).
"""
from prodigy.util.deprecation import module_getattr
from prodigy.analysis.ai_candidates import (FORMS, SYSTEM_PROMPT, TARGET_PARAMS, AIConfigurationError, AIRequestError,
                                            CandidateError, candidate_from_answer, get_provider, prompt)
from prodigy.analysis.analyzer import analyzer_in, frame_in
from prodigy.analysis.context import ProgramState
from prodigy.analysis.equivalence.verdict import (UNKNOWN, CheckOutcome, Comparison, EquivalenceVerdict, Failed,
                                                  analyse_on_input, compare, decide, different_variables, find_witness,
                                                  run_check, show_valuation)
from prodigy.analysis.loops.invariants.second_order import Different, Equal, Undecided
from prodigy.distribution.gf.rules.positivity.heuristics_factory import PositivityHeuristics
from prodigy.analysis.loops.invariants.exact.heuristics.strategies import (DEFAULT_MAX_DEGREE,
                                                                           SELECTABLE_POSITIVITY_HEURISTICS,
                                                                           SynthesisStrategies)
from prodigy.analysis.loops.invariants.exact.heuristics.templates.templates_factory import TemplateHeuristics
from prodigy.analysis.loops.invariants.exact.invariant_synthesis import (DEFAULT_SYNTHESIS_TIME_LIMIT,
                                                                         DEFAULT_TEMPLATE_TIME_LIMIT,
                                                                         RationalFunctionEnumeration, SynthesisRun,
                                                                         synthesize_evt_invariants)
from prodigy.analysis.loops.invariants.exact.invariant_verification import UserInput, evt_invariant_check
from prodigy.analysis.independence import independent_vars
from prodigy.analysis.input_distribution import InputDistributionError, input_distribution_from_text
from prodigy.analysis.instructionhandler.program_info import ProgramInfo
from prodigy.analysis.joint_grid import (GRID_HEADER, MAX_AXIS, GridAxes, GridError, GridWindow, Window, check_window,
                                         grid_from_known, joint_grid)
from prodigy.analysis.loops.api import Guarantee
from prodigy.analysis.loops.invariants.bounds.parameters import TemplateShape
from prodigy.analysis.loops.invariants.bounds.problem import load_problem
from prodigy.analysis.loops.invariants.bounds.sandwich import linear_program_search, print_result, write_json
from prodigy.analysis.loops.invariants.bounds.subinvariant import (check_finite_occupation_subinvariant,
                                                                   evt_subinvariant_verification)
from prodigy.analysis.nested_inference import assigned_dist_variables
from prodigy.analysis.solver.solver_type import SolverType

__all__ = [
    # running instructions in a given session
    "analyzer_in", "frame_in", "ProgramInfo", "ProgramState", "InputDistributionError", "input_distribution_from_text",
    # option enums of the loop strategies
    "DEFAULT_MAX_DEGREE", "SELECTABLE_POSITIVITY_HEURISTICS", "PositivityHeuristics", "SolverType",
    "SynthesisStrategies", "TemplateHeuristics",
    # occupation invariants and the linear program
    "DEFAULT_SYNTHESIS_TIME_LIMIT", "DEFAULT_TEMPLATE_TIME_LIMIT", "RationalFunctionEnumeration", "SynthesisRun",
    "UserInput", "check_finite_occupation_subinvariant", "TemplateShape", "load_problem", "linear_program_search",
    "print_result", "write_json",
    # deprecated (v0.7.0, removed in v0.8.0)
    "evt_invariant_check", "evt_subinvariant_verification", "synthesize_evt_invariants",
    # independence
    "independent_vars",
    # comparison of two programs
    "UNKNOWN", "CheckOutcome", "Comparison", "Different", "Equal", "EquivalenceVerdict", "Failed", "Undecided",
    "analyse_on_input", "compare", "decide", "different_variables", "find_witness", "run_check", "show_valuation",
    # GUI: joint view, diagnostics
    "GRID_HEADER", "MAX_AXIS", "GridAxes", "GridError", "GridWindow", "Window", "Guarantee", "check_window",
    "grid_from_known", "joint_grid", "assigned_dist_variables",
    # GUI: candidates of a language model
    "FORMS", "SYSTEM_PROMPT", "TARGET_PARAMS", "AIConfigurationError", "AIRequestError", "CandidateError",
    "candidate_from_answer", "get_provider", "prompt",
]

__getattr__ = module_getattr(__name__, {"evt_sandwich": "linear_program_search"}, since="v0.7.0", until="v0.8.0")
