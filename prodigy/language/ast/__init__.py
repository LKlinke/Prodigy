# pylint: disable=line-too-long  # style as taken over from probably
r"""
---
AST
---

All data types to represent a program.

.. note::

    For our AST types, most "sum types" have a normal Python superclass (e.g. :class:`TypeClass` for types), but also a Union type (e.g. :data:`Type`).
    **Prefer using the Union type, as it allows for exhaustiveness checking by mypy.**

    In some rare cases, it's necessary to tell mypy that an object of a superclass type is actually in the respective union.
    Use ``cast`` methods, e.g. :meth:`InstrClass.cast` to go from :class:`InstrClass` to :data:`Instr`.

    Also note that ``isinstance`` checks must be done against the superclasses, because Python's Union does not yet work with ``isinstance``.

Program
#######
.. autoclass:: Program

    .. automethod:: __str__

Types
#####
.. autodata:: Type
.. autoclass:: BoolType
.. autoclass:: NatType
.. autoclass:: Bounds
.. autoclass:: RealType

Declarations
############
.. autodata:: Decl
.. autoclass:: VarDecl
.. autoclass:: ConstDecl
.. autoclass:: ParameterDecl
.. autoclass:: FunctionDecl
.. autoclass:: Function


.. _expressions:

Expressions
###########

In the AST, a bunch of different things that look like program expressions are
lumped together. Formally, let a state :math:`\sigma \in \Sigma` consists of a
bunch of values for each variable, and be represented by a function of type
:math:`\sigma : \text{Var} \to \text{Value}`.

First, there are *state expressions* that, given a state :math:`\sigma`, compute
some value to be used later in the program itself: :math:`\Sigma \to
\text{Value}`. There are two types of expressions we call *monadic expressions*:
:class:`UniformExpr` and :class:`CategoricalExpr`. They map a state to a
distribution of values: :math:`\Sigma \to \text{Dist}[\Sigma]`. And
*expectations* are also expressed using :data:`Expr`, but they are actually a
mapping of states to *expected values*: :math:`\Sigma \to \mathbb{R}`.

.. autodata:: Expr
.. autodata:: DistrExpr
.. autoclass:: VarExpr
.. autoclass:: BoolLitExpr
.. autoclass:: NatLitExpr
.. autoclass:: RealLitExpr
.. autoclass:: Unop
.. autoclass:: UnopExpr
.. autoclass:: Binop
.. autoclass:: BinopExpr
.. autoclass:: DUniformExpr
.. autoclass:: CUniformExpr
.. autoclass:: BernoulliExpr
.. autoclass:: GeometricExpr
.. autoclass:: PoissonExpr
.. autoclass:: LogDistExpr
.. autoclass:: BinomialExpr
.. autoclass:: IidSampleExpr
.. autoclass:: CategoricalExpr
.. autoclass:: SubstExpr
.. autoclass:: FunctionCallExpr
.. autoclass:: MathFunction
    :members: spelling, is_extremum, named
.. autoclass:: MathCallExpr
.. autoclass:: Constant
    :members: spelling, named
.. autoclass:: ConstantExpr
.. autoclass:: InferExpr
.. autoclass:: SampleExpr
.. autoclass:: ProbabilityExpr
.. autoclass:: ExpectationExpr

Instructions
############
.. autodata:: Instr
.. autodata:: Query
.. autoclass:: SkipInstr
.. autoclass:: WhileInstr
.. autoclass:: IfInstr
.. autoclass:: AsgnInstr
.. autoclass:: ChoiceInstr
.. autoclass:: LoopInstr
.. autoclass:: ObserveInstr
.. autoclass:: ExpectationInstr
.. autoclass:: VarianceInstr
.. autoclass:: CovarianceInstr
.. autoclass:: OptimizationType
.. autoclass:: OptimizationQuery
.. autoclass:: ProbabilityQueryInstr
.. autoclass:: PrintInstr
.. autoclass:: PlotInstr
.. autoclass:: LocalDeclInstr

Superclasses
############
These are only used for use with isinstance.
Otherwise use corresponding Union types instead.

.. autoclass:: TypeClass
.. autoclass:: DeclClass

.. autoclass:: ExprClass

.. autoclass:: InstrClass

.. autoclass:: Node
"""

from .ast import Node, Var
from .declarations import (ConstDecl, Decl, Function, FunctionDecl,
                           ParameterDecl, VarDecl)
from .expressions import (Binop, BinopExpr, BoolLitExpr, CategoricalExpr, Constant, ConstantExpr, Expr,
                          ExpectationExpr, ExprClass, FunctionCallExpr,
                          InferExpr, MathCallExpr, MathFunction, NatLitExpr, ProbabilityExpr,
                          RealLitExpr, SampleExpr, SubstExpr, Unop,
                          UnopExpr, VarExpr)
from .instructions import (AsgnInstr, ChoiceInstr, CovarianceInstr, VarianceInstr, ExpectationInstr, IfInstr,
                           Instr, InstrClass, LocalDeclInstr, LoopInstr,
                           ObserveInstr,
                           OptimizationQuery, OptimizationType, PlotInstr,
                           PrintInstr, ProbabilityQueryInstr, Query,
                           QueryInstr, SkipInstr, WhileInstr, AbortInstr)
from .program import Program
from .types import BoolType, Bounds, DistributionType, NatType, RealType, Type
from .walk import (Walk, mut_expr_children, walk_expr, walk_instrs, instr_exprs, mut_instr_exprs, walk_instr_exprs,
                   name_uses, names_in)

# the API of the package (#379, step 1)
__all__ = ["Node", "Var", "ConstDecl", "Decl", "Function", "FunctionDecl", "ParameterDecl", "VarDecl", "Binop",
           "BinopExpr", "BoolLitExpr", "CategoricalExpr", "Constant", "ConstantExpr", "Expr", "ExpectationExpr",
           "ExprClass", "FunctionCallExpr", "InferExpr", "MathCallExpr", "MathFunction", "NatLitExpr",
           "ProbabilityExpr", "RealLitExpr", "SampleExpr", "SubstExpr", "Unop", "UnopExpr",
           "VarExpr", "AsgnInstr", "ChoiceInstr", "CovarianceInstr", "VarianceInstr",
           "ExpectationInstr", "IfInstr", "Instr", "InstrClass", "LocalDeclInstr", "LoopInstr", "ObserveInstr",
           "OptimizationQuery", "OptimizationType", "PlotInstr", "PrintInstr", "ProbabilityQueryInstr", "Query",
           "QueryInstr", "SkipInstr", "WhileInstr", "AbortInstr", "Program", "BoolType", "Bounds",
           "DistributionType", "NatType", "RealType", "Type", "Walk", "mut_expr_children", "walk_expr",
           "walk_instrs", "instr_exprs", "mut_instr_exprs", "walk_instr_exprs", "name_uses", "names_in"]
