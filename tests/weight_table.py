"""
A measure that is not held as a generating function (test code only): a table of the weights of finitely many states.

:class:`WeightTable` shows what the analysis needs of a :class:`~prodigy.distribution.measure.Measure`, and which parts
of it need a formula. It has the statements and questions that ``tests/analysis/test_measure_without_function.py``
uses; every other method raises ``NotImplementedError`` with its name.
"""
from collections import defaultdict
from fractions import Fraction

from prodigy.distribution import result
from prodigy.distribution.measure import MassKnowledge, Measure
from prodigy.distribution.values import Difference, NegativeCoefficient, Proven, Refuted, State
from prodigy.language.evaluation import holds_in, value_in
from prodigy.language.numeric import constant_value


def _number(weight):
    return Fraction(weight) if isinstance(weight, (int, Fraction)) else constant_value(weight)


def _result(weight):
    return result.rational(weight.numerator, weight.denominator)


def _names(variables):
    return {str(variable) for variable in variables}


class WeightTable(Measure):
    """``weights`` maps the values of ``names`` (in this order) to rational weights; the other states have weight 0."""

    generating_function = None
    proof = None
    unproven_reason = None
    mass_knowledge = MassKnowledge.FINITE
    parameters = frozenset()
    parameter_types = {}

    def __init__(self, names, weights):
        self.names = tuple(names)
        self.weights = {state: weight for state, weight in weights.items() if weight}
        assert all(weight > 0 for weight in self.weights.values())

    @classmethod
    def one(cls, *names):
        return cls(names, {(0,) * len(names): Fraction(1)})

    def _states(self):
        return ((dict(zip(self.names, state, strict=True)), weight) for state, weight in self.weights.items())

    def _table(self, names, rows):
        """The table of the (state, weight) pairs ``rows``, summed by the values of ``names`` (0 if a state has
        none)."""
        weights = defaultdict(Fraction)
        for state, weight in rows:
            weights[tuple(state.get(name, 0) for name in names)] += weight
        return WeightTable(names, weights)

    # -- names --
    @property
    def variables(self):
        return frozenset(self.names)

    @property
    def symbols(self):
        return self.variables

    def with_variables(self, *variables):
        return self._table(tuple(sorted(variables)), self._states())

    def with_parameters(self, *parameters):
        assert not parameters
        return self

    def with_parameter_types(self, types):
        assert not types
        return self

    def with_finite_mass(self):
        return self

    # -- statements --
    def zero(self):
        return WeightTable(self.names, {})

    def split(self, guard):
        rows = [(holds_in(guard, state), state, weight) for state, weight in self._states()]
        return (self._table(self.names, ((state, weight) for holds, state, weight in rows if holds)),
                self._table(self.names, ((state, weight) for holds, state, weight in rows if not holds)))

    def restrict(self, condition):
        return self.split(condition)[0]

    def outside(self, guard):
        return self.split(guard)[1]

    def assign(self, variable, value):
        return self._table(self.names, (({**state, variable: int(_number(value_in(value, state)))}, weight)
                                        for state, weight in self._states()))

    def sample(self, variable, call):
        low, high = (int(_number(argument)) for argument in call.params[0])
        assert call.function == "unif"
        share = Fraction(1, high - low + 1)
        return self._table(self.names, (({**state, variable: value}, weight * share)
                                        for state, weight in self._states() for value in range(low, high + 1)))

    def sample_from(self, variable, distribution):
        drawn = [(state[variable], _number(weight)) for weight, state in distribution.terms()]
        return self._table(self.names, (({**state, variable: value}, weight * share)
                                        for state, weight in self._states() for value, share in drawn))

    def eliminate(self, *variables):
        removed = _names(variables)
        return self._table([name for name in self.names if name not in removed], self._states())

    def weighted(self, probability):
        rows = [(_number(value_in(probability, state)), state, weight) for state, weight in self._states()]
        return (self._table(self.names, ((state, weight * share) for share, state, weight in rows)),
                self._table(self.names, ((state, weight * (1 - share)) for share, state, weight in rows)))

    def scale(self, weight):
        return self._table(self.names, ((state, _number(weight) * old) for state, old in self._states()))

    def mix(self, weight, other):
        return self.scale(weight) + other.scale(1 - _number(weight))

    def __add__(self, other):
        if not isinstance(other, WeightTable):
            raise NotImplementedError("The sum of a table and a measure held in another way is not implemented")
        names = tuple(sorted(self.variables | other.variables))
        return self._table(names, [*self._states(), *other._states()])

    # -- operations of measures --
    def condition(self, violation):
        passed = 1 - _number(violation.mass())
        return self._table(self.names, ((state, weight / passed) for state, weight in self._states()))

    def marginal(self, *variables):
        return self.eliminate(*(self.variables - _names(variables)))

    # -- results --
    def mass(self):
        return _result(sum(self.weights.values(), Fraction(0)))

    def mass_of(self, condition):
        return self.restrict(condition).mass()

    def integral(self, expression):
        return _result(sum((_number(value_in(expression, state)) * weight for state, weight in self._states()),
                           Fraction(0)))

    def terms(self):
        return ((_result(weight), State(state)) for state, weight in self._states())

    def mass_difference(self, other):
        return _result(_number(self.mass()) - _number(other.mass()))

    # -- questions --
    def is_literally_zero(self):
        return not self.weights

    def has_finite_support(self):
        return True

    def has_finite_mass(self):
        return Proven("finitely many states")

    def is_zero(self):
        return self.is_less_or_equal(self.zero())

    def _rest(self, other):
        """The state with the largest ``self - other`` and that difference, over all states of either."""
        keys = sorted(self.weights.keys() | other.weights.keys())
        state = max(keys, key=lambda key: self.weights.get(key, 0) - other.weights.get(key, 0), default=None)
        return state, 0 if state is None else self.weights.get(state, 0) - other.weights.get(state, 0)

    def is_equal(self, other, *, engine_only=False):
        for one, two in ((self, other), (other, self)):
            state, rest = one._rest(two)
            if rest > 0:
                return Refuted("the weights differ", Difference(str(rest), dict(zip(self.names, state, strict=True))))
        return Proven("the same weights")

    def is_less_or_equal(self, other):
        state, rest = self._rest(other)
        if rest > 0:
            return Refuted("a weight is larger",
                           NegativeCoefficient(str(-rest), dict(zip(self.names, state, strict=True))))
        return Proven("no weight is larger")

    def __str__(self):
        return str(self.weights)


def _missing(name):
    def method(self, *_, **__):
        raise NotImplementedError(f"the test measure has no {name}")
    return method


for _name in WeightTable.__abstractmethods__:
    setattr(WeightTable, _name, _missing(_name))
WeightTable.__abstractmethods__ = frozenset()
