# pylint: disable=invalid-name,import-outside-toplevel
# Names follow the mathematics (H, Psi, A, b, ...); scipy and FLINT are imported where they are needed.
"""
A single-loop program split into the parts used by the lower-bound modes: the loop-free prefix (which
determines the initial measure ``g`` of the loop), the loop, and the loop-free epilogue with its queries.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from prodigy.language import (AsgnInstr, ExpectationInstr, Expr, FunctionCallExpr, Instr, PlotInstr, PrintInstr,
                              ProbabilityQueryInstr, Program, VarExpr, WhileInstr)
from prodigy.language.fragments import (TEMPLATE_CALCULUS, WITHOUT_OBSERVE, Stmt, UnsupportedProgram, check,
                                        check_expression, outside)

from prodigy.analysis.loops.api import QueryKey, query_key
from prodigy.analysis.loops.invariants.bounds import explicit
from prodigy.analysis.loops.invariants.bounds.fragment import branches, call_arguments, eval_number, split_program


@dataclass
class Query:
    kind: str          # "?Pr" or "?Ex"
    expr: Expr
    text: str          # for output
    key: QueryKey      # loops.api.query_key, how the query handler finds it


# A record: the parts of one loop problem (prefix, loop, epilogue, queries).
@dataclass
class LoopProblem:  # pylint: disable=too-many-instance-attributes
    variables: List[str]
    prefix: List[Instr]
    guard: Expr
    body: List[Instr]
    epilogue: List[Instr]
    queries: List[Query] = field(default_factory=list)
    forced_rates: Dict[str, Tuple[Fraction, int]] = field(default_factory=dict)   # variable -> (rate, period)
    initial_state: Optional[Tuple[int, ...]] = None
    init_form: Optional[tuple] = None          # (numerator, Denominator) of an explicitly given initial measure

    @property
    def d(self) -> int:
        return len(self.variables)

    def initial_measure(self, cap: int = 400) -> explicit.WeightTable:
        """The initial measure ``g`` of the loop as an explicit measure (exact; infinite tails are truncated after
        ``cap`` values per variable)."""
        if self.init_form is not None:
            from prodigy.analysis.loops.invariants.bounds.egcalc import GFCalculus
            numer, den = self.init_form
            calc = GFCalculus(self.variables, den)
            box = [max(e[i] for e in numer) + (cap if den.r[i] != 0 else 0) for i in range(self.d)] if numer else \
                [0] * self.d
            arr = calc.expand(numer, box)
            import numpy as np
            meas = {tuple(int(v) for v in idx): arr[idx] for idx in np.ndindex(*arr.shape) if arr[idx] != 0}
            return explicit.apply(self.prefix, meas, self.variables)
        start = self.initial_state or tuple([0] * self.d)
        return explicit.apply(self.prefix, {start: Fraction(1)}, self.variables)

    def describe(self) -> str:
        return f"while {self.guard} with {len(self.queries)} queries over {self.variables}"


def _geometric_samples(stmt: Stmt, acc: Dict[str, Tuple[Fraction, int]]) -> Dict[str, Tuple[Fraction, int]]:
    """The variables that ``stmt`` samples from a geometric distribution, with the rate and period of its factor."""
    if isinstance(stmt, Sequence):
        for instr in stmt:
            _geometric_samples(instr, acc)
        return acc
    if isinstance(stmt, AsgnInstr) and isinstance(stmt.rhs, FunctionCallExpr) and str(stmt.rhs.function) == "geometric":
        q, var = eval_number(call_arguments(stmt.rhs)[0]), str(stmt.lhs)
        if var in acc and acc[var] != (1 - q, 1):
            raise UnsupportedProgram(f"variable {var} is sampled from geometric distributions with different "
                                     f"parameters")
        acc[var] = (1 - q, 1)
    for branch in branches(stmt):
        _geometric_samples(branch, acc)
    return acc


_OBSERVE = ("observe is not supported by the lower-bound modes: conditioning has to be distinguished from "
            "non-termination (Klinkenberg et al., OOPSLA 2024), which these modes do not do yet")


def _query(kind: str, expr: Expr) -> Query:
    check_expression(TEMPLATE_CALCULUS, expr)
    return Query(kind, expr, str(expr), query_key(kind, expr))


def load_problem(program: Program) -> LoopProblem:
    """Split a program with exactly one top-level loop (and no nested loops) into a :class:`LoopProblem`."""
    prefix, loop, rest = split_program(program)
    assert isinstance(loop, WhileInstr)
    variables = [str(v) for v in program.variables.keys()]
    queries: List[Query] = []
    epi: List[Instr] = []
    for ins in rest:
        if isinstance(ins, ProbabilityQueryInstr):
            queries.append(_query("?Pr", ins.expr))
        elif isinstance(ins, ExpectationInstr):
            queries.append(_query("?Ex", ins.expr))
        elif isinstance(ins, WhileInstr):
            raise UnsupportedProgram("only programs with a single loop are supported")
        elif isinstance(ins, (PlotInstr, PrintInstr)):
            continue
        else:
            epi.append(ins)
    for part in (prefix, loop.body, epi):
        check(TEMPLATE_CALCULUS, part)
    check_expression(TEMPLATE_CALCULUS, loop.cond)
    forced = _geometric_samples(prefix, {})
    if _geometric_samples(loop.body, {}) or _geometric_samples(epi, {}):
        raise UnsupportedProgram("geometric sampling is only supported before the loop")
    if any(outside(WITHOUT_OBSERVE, part) is not None for part in (prefix, loop.body, epi)):
        raise UnsupportedProgram(_OBSERVE)
    return LoopProblem(variables=variables, prefix=prefix, guard=loop.cond, body=list(loop.body), epilogue=epi,
                       queries=queries, forced_rates=forced)


def queries_after(program: Program, loop: WhileInstr) -> List[Query]:
    """The ``?Pr`` and ``?Ex`` queries that directly follow ``loop`` at the top level of ``program`` (``!Plot`` and
    ``!Print`` are skipped; any other instruction ends the list). Marginal queries ``?Pr[x]`` and queries outside the
    supported expressions are left out."""
    instructions = list(program.instructions)
    index = next((i for i, ins in enumerate(instructions) if ins is loop), None)
    if index is None:
        return []
    queries: List[Query] = []
    for ins in instructions[index + 1:]:
        if isinstance(ins, (PlotInstr, PrintInstr)):
            continue
        if not isinstance(ins, (ProbabilityQueryInstr, ExpectationInstr)):
            break
        kind = "?Pr" if isinstance(ins, ProbabilityQueryInstr) else "?Ex"
        if kind == "?Pr" and isinstance(ins.expr, VarExpr):
            continue
        try:
            queries.append(_query(kind, ins.expr))
        except UnsupportedProgram:
            continue
    return queries


def problem_from_loop(loop: WhileInstr, variables: List[str], init_expr: str) -> LoopProblem:
    """A :class:`LoopProblem` for a loop whose input distribution is given as a generating function (used by the
    interactive modes of the while handler)."""
    from prodigy.distribution.gf.rules.product_form import to_product_form
    form = to_product_form(init_expr, variables)
    if form is None:
        raise UnsupportedProgram(f"the input distribution {init_expr} is not a rational generating function with "
                                 f"a product denominator")
    numer, den = form
    check(TEMPLATE_CALCULUS, loop.body)
    check_expression(TEMPLATE_CALCULUS, loop.cond)
    if _geometric_samples(loop.body, {}):
        raise UnsupportedProgram("geometric sampling is only supported before the loop")
    if outside(WITHOUT_OBSERVE, loop.body) is not None:
        raise UnsupportedProgram(_OBSERVE)
    forced = {v: (r, p) for v, r, p in zip(variables, den.r, den.p, strict=True) if r != 0}
    return LoopProblem(variables=list(variables), prefix=[], guard=loop.cond, body=list(loop.body), epilogue=[],
                       queries=[], forced_rates=forced, init_form=(numer, den))
