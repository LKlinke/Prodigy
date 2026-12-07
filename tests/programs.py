"""
Programs that several test files analyse (#515), so that they are written once. A test that needs its own queries
appends them with :func:`with_queries`; the line numbers of the program itself stay the same.
"""

GEOMETRIC_LOOP = """x: nat;
c: nat;
x = 1;
while (x == 1) {
    {
        x = 0;
    } [1/2] {
        c = c + 1;
    }
}
"""
"""A fair coin is flipped until it shows heads (``x = 0``); ``c`` counts the tails: geometric(1/2). Its exact occupation
invariant is ``(x + 1/2)/(1 - c/2)``."""

BIASED_WALK = """x: nat;
x = 1;
while (x > 0) {
    {
        x = x - 1;
    } [1/3] {
        x = x + 1;
    }
}
query Pr[x == 0];
"""
"""A random walk that steps down with probability 1/3: it terminates with probability 1/2 only."""


def with_queries(program: str, *queries: str) -> str:
    """``program`` followed by one ``query`` statement per query, e.g. ``with_queries(GEOMETRIC_LOOP, "Ex[c]")``."""
    return program + "".join(f"query {query};\n" for query in queries)
