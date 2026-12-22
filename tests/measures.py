"""Measures for tests, made from generating functions that are measures by construction."""
from prodigy.distribution import GeneratingFunction
from prodigy.distribution.measure import GFMeasure, Measure, as_unproven_measure


def measure(function: GeneratingFunction) -> Measure:
    """``function`` as a measure of finite mass. Its sign is proven here; the test knows that its mass is finite."""
    converted = GFMeasure.from_function(function)
    assert isinstance(converted, GFMeasure), converted
    return converted.with_finite_mass()


def unproven(function: GeneratingFunction) -> Measure:
    """``function`` where a measure is needed and the proof does not matter, e.g. with a parameter of unknown sign."""
    return as_unproven_measure(function, "a test")
