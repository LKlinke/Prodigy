"""
Deprecated (v0.7.0, removed in v0.8.0): the presets of v0.6. A strategy is now one
:class:`~prodigy.analysis.loops.api.LoopStrategy` of a candidate generator, a proof rule, a stopping policy and a
presentation; the roles and the candidates are in :mod:`prodigy.analysis.loops.api`, the generators next to the
strategies that use them (``docs/source/design-measure.md`` §6.4, §7.3). The old names forward with a
``DeprecationWarning``; ``Preset`` and ``Presentation`` (flattened into ``LoopStrategy``), the source ``user``
(now the generator ``UserInput``) and the candidate origins raise an :class:`ImportError` that names the replacement.
"""
import importlib
import warnings
from typing import Dict, Tuple

_RENAMED: Dict[str, Tuple[str, str]] = {
    "Candidate": ("prodigy.analysis.loops.api", "Candidate"),
    "Source": ("prodigy.analysis.loops.api", "CandidateGenerator"),
    "one": ("prodigy.analysis.loops.api", "one"),
    "only": ("prodigy.analysis.loops.api", "only"),
    "INVARIANT": ("prodigy.analysis.loops.api", "CandidateKind.SUPERINVARIANT"),
    "SUBINVARIANT": ("prodigy.analysis.loops.api", "CandidateKind.FINITE_SUBINVARIANT"),
    "PROGRAM": ("prodigy.analysis.loops.api", "CandidateKind.SECOND_ORDER_SUPERINVARIANT"),
}

_REMOVED: Dict[str, str] = {
    "Preset": "Preset was flattened into prodigy.analysis.loops.api.LoopStrategy in v0.7.0 (#572): a strategy "
              "takes generator=, rule=, stop=, during= and outcome= itself",
    "Presentation": "Presentation was flattened into prodigy.analysis.loops.api.LoopStrategy in v0.7.0 (#572): "
                    "use its fields outcome= and during=",
    "user": "The source user(param, kind) became the generator UserInput(task, stop, param=..., kind=...) of "
            "prodigy.analysis.loops.invariants.exact.invariant_verification in v0.7.0 (#572)",
    "USER": "Candidate origins were replaced by the name of the generator in v0.7.0 (#572): Candidate.generator",
    "TEMPLATES": "Candidate origins were replaced by the name of the generator in v0.7.0 (#572): Candidate.generator",
    "LANGUAGE_MODEL": "Candidate origins were replaced by the name of the generator in v0.7.0 (#572): "
                      "Candidate.generator",
    "EXTRAPOLATION": "Candidate origins were replaced by the name of the generator in v0.7.0 (#572): "
                     "Candidate.generator",
}


def __getattr__(name: str) -> object:
    if name in _REMOVED:
        raise ImportError(_REMOVED[name], name=__name__)
    if name in _RENAMED:
        module, new = _RENAMED[name]
        warnings.warn(f"{__name__}.{name} was renamed to {module}.{new} in v0.7.0; the old name is removed in "
                      "v0.8.0", DeprecationWarning, stacklevel=2)
        value: object = importlib.import_module(module)
        for part in new.split("."):
            value = getattr(value, part)
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
