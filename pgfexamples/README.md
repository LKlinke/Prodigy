# Examples

The example programs of Prodigy, in the `.ppy` syntax (see the language reference in the documentation): the GUI's
library, the inputs of many tests, the simulator comparison, the benchmark set and the golden comparison
(`make golden`).

**The catalog.** Every program `<name>.ppy` has a sidecar `<name>.toml` next to it: its id, title, tags, where it
also appears (provenance), and one table per use (the task, the loop decisions, the input, the second program or the
invariants, the outcome recorded on `main`). Files without a sidecar are companions that a use refers to: the
invariants of a loop (`invariants/`), the second program of a loop-free equivalence (`<name>2.ppy`). The schema, the
tools and the inventory are in `docs/source/examples.md`.

```sh
python -m prodigy.examples list               # every use, with its file
python -m prodigy.examples show geometric     # a program, its uses and their command lines
python -m prodigy.examples check              # schema and references
```

**A new example** gets a sidecar; the catalog test (`tests/examples/test_catalog.py`) fails for a `.ppy` that is
neither a program with a sidecar nor a companion, and for a second copy of a program that is already there (declare
an intended variant with `variant_of`). Tests refer to examples by id, never by path.

**The folders** group the programs by the GUI's categories:

```
pgfexamples/
├── equivalence                     # equivalence of two programs (loop_free, loopy with invariants/)
├── independence                    # independence of variables
├── inference                       # the posterior distribution (loop_free, loopy, conditioning, nested)
│   └── loopy/hard_distributions    # heavy tails, non-rational generating functions (see its README)
├── invariant_synthesis             # synthesis of expected-visiting-time invariants
├── lower_bounds                    # lower and upper bounds (exact, sandwich, conditioning)
└── template_parameter_synthesis    # equivalence with parameters (with invariants/)
```

The first-line comments (`# check_equality …`, `# skip`) are what the catalog was generated from; the catalog test
checks that the GUI library they describe is the same. A folder of one's own given to `prodigy web --examples`
needs no sidecars and is read by these first-line rules.
