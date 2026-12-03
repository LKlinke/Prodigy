# Examples

The example programs of Prodigy, in the `.ppy` syntax (see the language reference in the documentation): the GUI's
library, the inputs of many tests, the simulator comparison, the benchmark set and the golden comparison
(`make golden`).

**The catalog.** Every program `<name>.ppy` has a sidecar `<name>.toml` next to it: its id, title, tags, where it
also appears (provenance), and one table per use (the task, the loop decisions, the input, the second program or the
invariants, the outcome recorded on `main`). Files without a sidecar are companions that a use refers to, named
after their program: `<name>.invariant.ppy` (`<name>.invariant1.ppy`, … for one invariant per loop),
`<name>.template.ppy` (an invariant with parameters), `<name>.other.ppy` (the second program of a loop-free
equivalence). The schema, the tools and the inventory are in `docs/source/examples.md`.

```sh
python -m prodigy.examples list               # every use, with its file
python -m prodigy.examples show geometric     # a program, its uses and their command lines
python -m prodigy.examples check              # schema and references
```

**A new example** gets a sidecar; the catalog test (`tests/examples/test_catalog.py`) fails for a `.ppy` that is
neither a program with a sidecar nor a companion, and for a second copy of a program that is already there (declare
an intended variant with `variant_of`). Tests refer to examples by id, never by path.

**The folders** group the programs by subject (a program is in one folder, whatever it is used for; the GUI's
categories come from the uses):

```
pgfexamples/
├── geometric             # loops left by a coin flip, counters, shifted, conditioned and parametric forms
├── random_walk           # walks in one and two dimensions, gambler's ruin, escape and drift examples
├── dice                  # dice by coins (Knuth–Yao, Fast Dice Roller), uniform sampling
├── coins                 # Bernoulli tricks, iid sums, conditioning on coins
├── games                 # Monty Hall, cowboys, coupon collector, puzzles
├── bayes                 # Bayesian networks and models with observe, nested inference
├── protocols             # BRP, lossy retransmission, oblivious transfer, PIR
├── control_flow          # several or nested loops, non-termination, functions, operator corner cases
└── hard_distributions    # heavy tails, non-rational generating functions (see its README)
```

The id of a program is its file name, unique in the whole folder, so a program can move to another folder without
changing its id. A folder of one's own given to `prodigy web --examples` needs no sidecars: it is read by the
first-line rules of the examples before the catalog (`# check_equality prog.ppy invariants/prog_invariant.ppy`,
`# skip`, …; `docs/source/examples.md`).
