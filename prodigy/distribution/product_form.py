"""Re-exports :mod:`prodigy.distribution.gf.rules.product_form` (moved in #511) until the end of v0.7.0."""

from prodigy.distribution.gf.rules.product_form import (
    Denominator,
    Exp,
    Num,
    ONE,
    ProductFormSeries,
    Value,
    ZERO,
    degrees,
    monomial,
    padd,
    pmul,
    pscale,
    pshift,
    rational_mass,
    to_product_form,
)

__all__ = ["Denominator", "Exp", "Num", "ONE", "ProductFormSeries", "Value", "ZERO", "degrees", "monomial", "padd",
           "pmul", "pscale", "pshift", "rational_mass", "to_product_form"]
